"""Add a low-rank, query-weighted Key correction after nonlocal mixing."""

import hashlib
from pathlib import Path

from build import materialize, swap

SOURCE = Path(__file__).resolve().parents[2] / "highrate/submissions/asp_nonlocal"
CODE_SHA = "96254b61161a8440d9f1151d1a7903caff6d74ba85bc936e2359658bf73cdb93"
ASSET_SHA = "73b92cf184354be055280a8af7b0b9ebbc91e6e15999260a2e2f6ec4666f1e26"


METHODS = '''
    axis_bytes = 24.0
    axis_charge = 1.12
    axis_future = 0.5
    axis_weight = 0.5
    axis_sensitivity = 0.65
    axis_relative = 0.0
    axis_gain = 0.8
    axis_ridge = 0.03
    axis_iterations = 6
    axis_cap = 4

    def direction_count(self, n):
        # A direction is an index, 128 INT8 elements, one FP16 scale,
        # four FP16 reconstruction levels and two bits per position.
        width = (n + 3)//4 + 140
        return min(288*self.axis_cap, max(0, int(self.axis_bytes*n-1536)//width))

    def axis_covariance(self, kv, queries, ids):
        # The two families are each averaged over the four GQA query heads
        # and their positions. Use the observed, post-RoPE coordinates.
        def second(q):
            x = q.reshape(8, -1, 128).float()
            return x.transpose(1, 2) @ x / x.size(1)
        share = self.axis_future
        if share < 1:
            c = torch.cat([second(q) for q in queries])
        if share > 0:
            probes = future_queries(self, kv, ids)
            future = torch.cat([second(q) for q, _ in probes])
            c = c.lerp(future, share) if share < 1 else future
        diag = c.diagonal(dim1=1, dim2=2)
        diag.add_(self.axis_ridge * diag.mean(1, True).clamp_min(1e-6))
        return torch.linalg.cholesky(c)

    def axis_fit(self, kv, layers, mask, scores, chol):
        n = mask.size(2)
        count = self.direction_count(n)
        if not count:
            return None
        # Weighted logit loss || sqrt(W) (E-Ehat) L ||_F^2, C = LL'.
        # GQA replay importance weights W, with previously coded rows
        # excluded. Work a layer at a time to bound temporary memory.
        w = scores / scores[:, :, 4:-4].mean(-1, True).clamp_min(1e-9)
        w = w.clamp(1e-5, 1e5).pow(self.axis_weight).clamp(0.25, 4.)
        w.masked_fill_(mask, 0)
        grams = []
        for i, ((key, _), (recovered, _, _)) in enumerate(zip(kv, layers)):
            e = key[0].float() - recovered[0].float()
            grams.append(e.transpose(1, 2) @ (w[i, :, :, None] * e))
        d = torch.cat(grams)
        a = chol.transpose(1, 2) @ d @ chol
        total = a.diagonal(dim1=1, dim2=2).sum(1, True).clamp_min(1e-6)
        a = (a + a.transpose(1, 2)) / (2*total[:, :, None])

        # Batched simultaneous power iteration with a deterministic dense
        # initial frame. Only four vectors per head need orthogonalization.
        x = torch.arange(1, 129, device=a.device, dtype=torch.float32)[:, None]
        y = torch.arange(1, self.axis_cap+1, device=a.device, dtype=torch.float32)
        u = (x*y*1.61803399).sin().expand(288, -1, -1)
        for _ in range(self.axis_iterations):
            t = a @ u
            cols = []
            for j in range(self.axis_cap):
                col = t[:, :, j]
                for older in cols:
                    col = col - (col*older).sum(1, True)*older
                cols.append(torch.nn.functional.normalize(col, dim=1, eps=1e-10))
            u = torch.stack(cols, 2)
        # Re-diagonalize only the small projected problem. This also
        # resolves close eigenvalues without 288 full 128x128 eigensolves.
        eig, rot = torch.linalg.eigh(u.transpose(1, 2) @ a @ u)
        u = u @ rot
        power = total.pow(1.0 - self.axis_relative)
        sens = self.params["sensitivity"].float().view(-1, 1).clamp_min(1e-9)
        price = eig.clamp_min(0) * power * sens.pow(self.axis_sensitivity)
        rank = price.flatten().topk(count, sorted=False).indices.sort().values
        heads, slot = rank // self.axis_cap, rank % self.axis_cap
        # Ehat = (E L U)(L^-T U)'. The triangular solve is batched across
        # all 288 heads and the decoder receives only the selected vectors.
        analysis = chol @ u
        basis = torch.linalg.solve_triangular(chol.transpose(1, 2), u, upper=True)
        basis = basis[heads, :, slot]
        step = (basis.abs().amax(1, True).clamp_min(1e-5) / 127).half()
        vectors = (basis / step).round().clamp(-127, 127).to(torch.int8)
        coeff = []
        for i, ((key, _), (recovered, _, _)) in enumerate(zip(kv, layers)):
            e = key[0].float() - recovered[0].float()
            coeff.append(e @ analysis[8*i:8*i+8])
        values = torch.cat(coeff)[heads, :, slot]
        weights = w.flatten(0, 1)[heads]
        codes, levels = axis_quantize(values, weights)
        return rank.short().cpu(), vectors.cpu(), step.cpu(), levels.cpu(), codes.cpu()

    def axis_restore(self, layers, mask, packet):
        if packet is None or self.axis_gain == 0:
            return
        n = mask.size(2)
        order, codes, step, levels, packed = packet
        idx = order.cuda().long()
        number = 288 * self.axis_cap
        basis = torch.zeros((number, 128), device=idx.device)
        basis[idx] = codes.cuda().float() * step.cuda() * self.axis_gain
        shifts = torch.arange(0, 8, 2, device=idx.device)
        sym = ((packed.cuda()[:, :, None] >> shifts) & 3).flatten(1)[:, :n]
        coeff = torch.zeros((number, n), device=idx.device)
        coeff[idx] = levels.cuda().float().gather(1, sym.long())
        coeff = coeff.view(36, 8, self.axis_cap, n).transpose(2, 3)
        basis = basis.view(36, 8, self.axis_cap, 128)
        for i, (key, _, _) in enumerate(layers):
            update = (coeff[i] @ basis[i]).masked_fill_(mask[i, :, :, None], 0)
            key[0].copy_((key[0].float() + update).bfloat16())

'''


QUANTIZE = '''

def axis_quantize(values, weights):
    """Weighted 1-D Lloyd fitting over only the positions without PQ."""
    mass = weights.sum(1, True).clamp_min(1e-8)
    mean = (values * weights).sum(1, True) / mass
    var = ((values-mean).square() * weights).sum(1, True) / mass
    center = mean + var.sqrt() * values.new_tensor([-1.51, -0.45, 0.45, 1.51])

    def assign(centers):
        lo, mid, hi = (0.5 * (centers[:, :-1] + centers[:, 1:])).split(1, 1)
        return (values > lo).byte() + (values > mid).byte() + (values > hi).byte()

    for _ in range(5):
        indices = assign(center)
        updates = []
        for j in range(4):
            w = weights * (indices == j)
            norm = w.sum(1)
            c = (w*values).sum(1) / norm.clamp_min(1e-8)
            updates.append(torch.where(norm > 0, c, center[:, j]))
        center = torch.stack(updates, 1)
    levels = center.half()
    index = assign(levels.float())
    index = torch.nn.functional.pad(index, (0, -index.size(1) % 4))
    a, b, c, d = index.reshape(len(values), -1, 4).unbind(2)
    return a + 4*b + 16*c + 64*d, levels
'''


def program():
    data = (SOURCE / "compress.py").read_bytes()
    if hashlib.sha256(data).hexdigest() != CODE_SHA:
        raise ValueError("asp_nonlocal source changed")
    if hashlib.sha256((SOURCE / "assets.pt").read_bytes()).hexdigest() != ASSET_SHA:
        raise ValueError("asp_nonlocal asset changed")
    code = data.decode()
    code = swap(code, "Nonlocal means over sparse correction rows.",
                "Nonlocal means and a query-weighted low-rank correction for missing keys.")
    code = swap(code, "    repeat_discount = 0.9", "    repeat_discount = 0.9\n" + METHODS)
    code = swap(code, "        wire, coeff = self.encode_packet(", "        wire, coeff, axis = self.encode_packet(")
    code = swap(code, "        return self.repack(wire), coeff", "        return self.repack(wire), coeff, axis")
    code = swap(code, "        wire, coeff = packet", "        wire, coeff, axis = packet")
    code = swap(code, "        labels = lexical_rows(ids)",
                """        chol = self.axis_covariance(kv, queries, ids) if self.direction_count(ids.numel()) else None
        labels = lexical_rows(ids)""")
    code = swap(code, "        coeff = transfer_rows(\n            self, self.recover(payload),",
                """        layers = self.recover(payload)
        coeff = transfer_rows(
            self, layers,""")
    code = swap(code, "        return (pack_wire(payload), None), coeff",
                """        axis = self.axis_fit(kv, layers, support, scores, chol)
        return (pack_wire(payload), None), coeff, axis""")
    code = swap(code, """        if self.repeat_mix:
            transfer_rows(
                self, layers, payload[0][0][1], coded_mask(payload),
                scale=coeff
            )
        return layers""", """        support = coded_mask(payload)
        if self.repeat_mix:
            transfer_rows(self, layers, payload[0][0][1], support, scale=coeff)
        self.axis_restore(layers, support, axis)
        return layers""")
    code = swap(code, "        rows = max(1, int((self.residual_budget*n-self.overhead-138*count)/self.price))",
                """        directions = self.direction_count(n)
        cost = (directions * ((n+3)//4 + 140) + 1536) if directions else 0
        available = self.residual_budget*n - self.overhead - 138*count - self.axis_charge*cost
        rows = max(1, int(available/self.price))""")
    # While estimating the neighbor slopes, apply their actual quantized
    # values immediately so the axis fit sees exactly the decoder's input.
    code = swap(code, """            coefficients.append(encoded)
        else:
            strength = (scale[i].float() / 100).gather(1, band) * obj.repeat_mix""",
                """            coefficients.append(encoded)
        if obj.repeat_mix:
            slopes = encoded if kv is not None else scale[i]
            strength = (slopes.float() / 100).gather(1, band) * obj.repeat_mix""")
    return code + QUANTIZE


if __name__ == "__main__":
    materialize("asp_kaxis", program(), SOURCE / "assets.pt")
