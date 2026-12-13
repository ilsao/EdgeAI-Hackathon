"""Independent rate-distortion version of the asp_dynamic shared sketch.

Each prefix determines a set of high-fidelity anchors. A leaf predicts its
continuous 256-dimensional sketch from one already reconstructed anchor.
All links are explicit and one level deep. For each token and each group of
64 PCA coordinates, solve a common-price distortion plus entropy objective.
Requantize the sparse residuals against the *actual* final reconstruction.

slim_bits=0 is the exact parent path at the same residual_budget. Otherwise
slim_bits is the desired symbol entropy in bits per coordinate, excluding
scales, links and headers. slim_bonus is the estimated savings to reinvest
in PQ bytes per token, not an archive cap. Compare actual serialized sizes.

Preparation is invariant across all slim controls. The regular and fast
interfaces share the same logical payload. The fast path omits wire coding,
so only fast=False is valid for compression-ratio comparisons.
"""
from hashlib import sha256

from build import SUB, materialize, swap


SOURCE = SUB / "asp_dynamic"
CODE = "405c4e319b1f4a63724cd4542eb277d2bceadbc90ee1254fb58695b13f9d9b8e"
ASSET = "f61f8d11032209da7e19fb156e1b2b039225e260ab5e01b12a13acc3149b2867"


OPTIONS = '''
    slim_bits = 2.30
    slim_bonus = 26.
    slim_anchors = .16
    slim_cos = .42
    slim_spectrum = .65
    slim_priority = .8
    slim_repack = 1.
    slim_grid = 16
'''


SKETCH = '''
def slim_values(side, dtype=torch.float32):
    """Read ordinary, conditional or temporary unquantized codes."""
    code, step = side[:2]
    if step is None:
        return code.to(dtype)
    x = code.cuda()
    z = torch.stack([x % 16, x // 16], -1).view(*step.shape, 64)
    x = ((z.to(dtype) - 7) * step.cuda()[:, :, None].to(dtype)).flatten(1)
    if len(side) == 3 and side[2] is not None:
        tape = standardize_bytes(zlib.decompress(side[2].numpy()))
        parent = tape[:2 * len(x)].view(torch.int16).long().cuda()
        alpha = tape[2 * len(x):].cuda().to(dtype) / 128.
        # Parents are literals. Do one gather with no dependency on row order.
        x = x + alpha[:, None] * x[parent]
    return x


def slim_predict(obj, x, original, groups, metric, priority):
    """Select representatives of recurrent lexical classes, then regress.

    Token identity only forms an encoder-side prior on who should be a
    literal. The predictor may use any of the chosen anchors in this text.
    Its coefficient and index are charged explicitly in the packet.
    """
    n = len(x)
    size = min(n, int(n * obj.slim_anchors))
    if size <= 0:
        return x, torch.zeros(n, device=x.device, dtype=torch.bool), None
    # Use the actual quantized anchor, so its error is not propagated.
    a = slim_values(original)
    clean = x * metric
    unit = torch.nn.functional.normalize(clean, dim=1, eps=1.e-6)
    label = groups[0]
    # Prefer a representative which offers substantial gain to multiple
    # occurrences. Remaining slots favor important tokens in any class.
    # Integer sums avoid atomics with order-dependent rounding when many
    # tokens have the same label.
    contribution = (unit * priority[:, None] * 1024.).round().int()
    mass = torch.zeros_like(contribution).index_add_(0, label, contribution)
    merit = (unit * mass[label].float()).sum(1) / 1024. + priority
    best = merit.new_full((n,), -torch.inf).scatter_reduce_(0, label, merit, reduce="amax")
    merit = torch.where(merit == best[label], merit, priority)
    merit[:4] = merit[-4:] = -torch.inf
    anchors = merit.topk(size, sorted=False).indices
    fixed = torch.zeros_like(merit, dtype=torch.bool)
    fixed[anchors] = True
    # Weighted least-squares parent minimizes ||x - a*alpha||^2.
    # The projected length against each unit direction ranks the parents.
    refs = a[anchors] * metric
    lengths = refs.norm(dim=1).clamp_min(1.e-6)
    keys = (refs / lengths[:, None]).half().T.contiguous()
    links = []
    for batch in unit.half().split(1024):
        links.append((batch @ keys).argmax(1))
    choice = torch.cat(links)
    parent = anchors[choice]
    coeff = (clean * refs[choice]).sum(1) / lengths[choice].square()
    q = (coeff * 128.).round().clamp(0, 255).byte()
    pred = a[parent] * (q.float()[:, None] / 128.)
    residue = x - pred
    after = (residue * metric).square().sum(1)
    before = clean.square().sum(1)
    use = (~fixed) & (after < (1. - obj.slim_cos**2) * before)
    parent = torch.where(use, parent, 0)
    q = torch.where(use, q, 0)
    meta = torch.cat([parent.short().view(torch.uint8), q]).cpu()
    links = standardize_bytes(zlib.compress(meta.numpy(), 1))
    return torch.where(use[:, None], residue, x), fixed, links


def slim_quantize(obj, x, original, scores, groups):
    """Allocate bits by Lagrangian optimization across 64-coordinate groups.

    For each group compare measured weighted distortion D to estimated
    entropy R. At multiplier lambda the decision is argmin(D + lambda*R).
    The selected aggregate R is non-increasing in lambda. The variance
    proxy is used only to allocate rate. The wire fits its own histograms.
    """
    n = len(x)
    sigma = obj.params["sigma"].float().flatten()
    metric = (sigma / sigma.mean().clamp_min(1.e-6)).clamp(.18, 8.).pow(obj.slim_spectrum)
    rel = scores / scores[:, :, 4:-4].mean(2, True).clamp_min(1.e-9)
    q = rel.clamp(.01, 20.).square().mean((0, 1)).sqrt()
    priority = (q / q[4:-4].mean().clamp_min(1.e-6)).clamp(.17, 6.).pow(obj.slim_priority)
    residue, fixed, links = slim_predict(obj, x, original, groups, metric, priority)
    y = residue.view(n, 4, 64)
    w = metric.square().view(1, 4, 64)
    # The original Lloyd scales and symbols of all anchors are preserved.
    s0 = y.abs().amax(-1).clamp_min(1.e-5) / 7.
    first = original[1].cuda().float()
    rates, losses, steps = [], [], []
    for f in (.82, 1., 1.24, 1.55, 1.93, 2.45, 3.11, 4., 5.3, 7., 9.5):
        s = s0 * f
        # One centroid step in the PCA metric. This helps the smallest
        # scales, where a few large coefficients reach the INT4 limits.
        sym = (y / s[:, :, None]).round().clamp(-7, 8)
        fit = (y * sym * w).sum(2) / (sym.square() * w).sum(2).clamp_min(1.e-6)
        s = torch.where(fit > 0, fit, s)
        if obj.slim_grid:
            s = ((s.log2() * obj.slim_grid).round() / obj.slim_grid).exp2()
        s = torch.where(fixed[:, None], first, s.clamp(1.e-6, 60000.).half().float())
        sym = (y / s[:, :, None]).round().clamp(-7, 8)
        losses.append(((y - sym * s[:, :, None]).square() * w).mean(2) * priority[:, None])
        rates.append(.5 * (1. + 17.07947 * sym.square().mean(2)).log2().clamp_max(8.))
        steps.append(s)
    R, D = torch.stack(rates), torch.stack(losses)
    lo = R.new_full((), -24.)
    hi = R.new_full((), 12.)
    for _ in range(18):
        price = (lo + hi) * .5
        k = (D + price.exp2() * R).argmin(0, keepdim=True)
        over = R.gather(0, k).mean() > obj.slim_bits
        lo, hi = torch.where(over, price, lo), torch.where(over, hi, price)
    k = (D + hi.exp2() * R).argmin(0, keepdim=True)
    step = torch.stack(steps).gather(0, k).squeeze(0).half()
    sym = ((y / step[:, :, None]).round().clamp(-7, 8) + 7).byte().flatten(1)
    code = sym[:, ::2] + 16 * sym[:, 1::2]
    code = torch.where(fixed[:, None], original[0].cuda(), code)
    return code.cpu(), step.cpu(), links


'''

ENTROPY = '''
def slim_tables(bins):
    # Four PCA bands and sixteen amplitude bins per band.
    cols = torch.arange(4, device=bins.device)
    return (bins.long() + 16 * cols[None, :]).repeat_interleave(32, 1)


def slim_plan(code):
    """Group-specific rANS laws for the selected quantizer resolutions."""
    values = code.cuda().long()
    digits = torch.stack([values >> 4, values & 15], 2)
    energy = (digits.float() - 7).square().view(len(values), 4, 64).mean(2)
    bins = (1.5 * energy.clamp_min(1.e-7).log2() + 9.).round().clamp(0, 15).byte()
    tables = slim_tables(bins)
    where = (tables[:, :, None] * 16 + digits).flatten(0, 1)
    counts = torch.zeros(64 * 16, 2, device=values.device, dtype=torch.int32)
    counts.scatter_add_(0, where, torch.ones_like(where, dtype=torch.int32))
    h = counts.view(64, 16, 2).transpose(1, 2).float().sqrt()
    hist = (h * (240. / h.amax((1, 2), keepdim=True).clamp_min(240.))).round().byte().cpu()
    packed = (bins[:, ::2] + 16 * bins[:, 1::2]).cpu()
    blob = standardize_bytes(zlib.compress(packed.numpy(), 1))
    return values, tables, hist, blob


'''


REFRESH = '''
    def refresh_pq(self, kv, payload, expanded, original):
        # The sparse symbols were assigned to errors around the *old* sketch.
        # Reassign the same positions around the decoded conditional sketch,
        # preserving the number of rows, edge fields and every mask bit.
        ((fields, side), extra), adjust = payload
        counts, edge, step, mask = fields[:4]
        center = slim_values(original).lerp(slim_values(side), self.slim_repack)
        gathered, places = [], []
        for pair, approx, active in zip(kv, predicted(self, (center, None)), expanded[2]):
            h, t = active[:2]
            gathered.append(torch.stack([
                (x[0, h, t].float() - y[h, t]).bfloat16()
                for x, y in zip(pair, approx)
            ], 1))
            places.append(t)
        positions = torch.cat(places)
        kc, vc, kg, vg = self.pq_symbols(gathered, positions, pq_plan(counts, positions.device))

        def nibble(g):
            return (10 * (g.float() / 88).log2()).round().clamp(0, 15).byte()

        gains = 16 * nibble(kg) + nibble(vg)
        packed = standardize_bytes(zlib.compress(gains.numpy(), 1))
        fields = (counts, edge, step, mask, kc, vc, packed)
        return ((fields, side), extra), adjust

'''


def sketch(raw):
    raw = swap(raw, "    postfit = False", OPTIONS + "    postfit = False")
    raw = swap(raw, "self.residual_budget*n-self.overhead-138*count",
               "(self.residual_budget + (self.slim_bonus if self.slim_bits else 0.))*n-self.overhead-138*count")
    for name in ("predicted", "shared"):
        left = raw.index(f"def {name}(obj, side):")
        right = raw.index('    y = (z * obj.params["sigma"])', left)
        raw = raw[:left] + f"def {name}(obj, side):\n    z = slim_values(side)\n" + raw[right:]
    left = raw.index("def normalized(obj, side):")
    right = raw.index("def lloyd(z):", left)
    raw = raw[:left] + SKETCH + "def normalized(obj, side):\n    return slim_values(side)\n\n\n" + raw[right:]
    # Share the stock product assignment loop between the original and
    # refreshed coding passes. The gather order stays (layer, head, token).
    left = raw.index("        fields = [None] * 4\n        picked = torch.cat(gathered)")
    right = raw.index("        edges = torch.stack(edge).float()", left)
    symbols = raw[left:right].replace("idx % n", "positions")
    raw = raw[:left] + "        fields = self.pq_symbols(gathered, idx % n, plan)\n" + raw[right:]
    raw = swap(raw, "    def fringe_encode(", REFRESH + """
    def pq_symbols(self, gathered, positions, plan):
""" + symbols + "        return fields\n\n    def fringe_encode(")
    raw = swap(raw, """            if self.postfit:
                del layers
                layers = self.recover(payload, expanded)
        coeff = transfer_rows(""", """            if self.postfit and not self.slim_bits:
                del layers
                layers = self.recover(payload, expanded)
        if self.slim_bits:
            if self.old_wire:
                raise ValueError("Conditional shared codes require the parallel wire")
            if not self.iters:
                code = normalized(self, side)
            coded = slim_quantize(self, code, payload[0][0][1], scores, groups)
            payload = replace(payload, coded)
            if self.slim_repack:
                payload = self.refresh_pq(kv, payload, expanded, side)
            if self.postfit:
                del layers
                if self.slim_repack:
                    del expanded
                    expanded = self.expand_rows(payload[0])
                layers = self.recover(payload, expanded)
        coeff = transfer_rows(""")
    return raw


def entropy(raw):
    # Keep the existing range-state handoff. Histograms with 64 rows select
    # group-conditioned symbols. Original 136-row tables are unmodified.
    raw = swap(raw, """def latent_encode(x, lanes=2048, bank=None):
    d, cls, hist, blob = latent_plan(x)""", ENTROPY + """def latent_encode(x, lanes=2048, bank=None, slim=False):
    if slim:
        d, tables, hist, blob = slim_plan(x)
    else:
        d, cls, hist, blob = latent_plan(x)""")
    raw = swap(raw, """        cls = torch.nn.functional.pad(cls, (0, pad // 128))
    tables = latent_classes(cls)""",
               """        if slim:
            tables = torch.nn.functional.pad(tables, (0, 0, 0, pad // 128))
        else:
            cls = torch.nn.functional.pad(cls, (0, pad // 128))
    if not slim:
        tables = latent_classes(cls)""")
    raw = swap(raw, """    cls = meta[:count].int()
    delta = meta[count:].clone().view(torch.int16).long()
    cls = torch.nn.functional.pad(cls, (0, steps * lanes // 128 - count))
    base = (latent_classes(cls) * 4096).int().view(-1, lanes)""", """    if len(hist) == 64:
        bins = torch.stack([meta % 16, meta // 16], 1).reshape(count, 4)
        tables = slim_tables(bins)
        tables = torch.nn.functional.pad(tables, (0, 0, 0, steps * lanes // 128 - count))
    else:
        cls = meta[:count].int()
        delta = meta[count:].clone().view(torch.int16).long()
        cls = torch.nn.functional.pad(cls, (0, steps * lanes // 128 - count))
        tables = latent_classes(cls)
    base = (tables * 4096).int().view(-1, lanes)""")
    raw = swap(raw, "output_size=136 * 4096", "output_size=len(hist) * 4096")
    raw = swap(raw, """    x = torch.stack([(raw >> 4), raw & 15], 2)
    idx = torch.arange(count, device=x.device)""", """    if len(hist) == 64:
        return raw.view(shape).cpu()
    x = torch.stack([(raw >> 4), raw & 15], 2)
    idx = torch.arange(count, device=x.device)""")
    return raw


def wire(raw):
    # Keep the lossless PQ context model conditioned on the reconstructed
    # shared signal. Both sides compute the same integer similarity keys.
    left = raw.index("    code, step = side", raw.index("def previous_rows("))
    right = raw.index("    x = (\n        (x * (384 /", left)
    raw = raw[:left] + """    n = len(side[0])
    x = slim_values(side, torch.float64)
""" + raw[right:]
    raw = swap(raw, """    ((fields, (code, step)), (idx, detail, scale)), (shift, shift_scale) = payload
    counts, edge, s, mask, k, v, gains = fields""", """    ((fields, side), (idx, detail, scale)), (shift, shift_scale) = payload
    code, step = side[:2]
    counts, edge, s, mask, k, v, gains = fields""")
    raw = swap(raw, "copy_encode(obj.params, fields, (code, step), raw[:2 * lanes])",
               "copy_encode(obj.params, fields, side, raw[:2 * lanes])")
    raw = swap(raw, """    latent = handoff(latent_encode(code, lanes=lanes, bank=bank))""",
               """    latent = handoff(latent_encode(code, lanes=lanes, bank=bank, slim=len(side) == 3))
    if len(side) == 3:
        latent = (*latent, side[2])""")
    raw = swap(raw, """    side = unpack_bytes(code, torch.uint8, (-1, 128), bank)
    sparse = mask_decode(counts, n, mask, bank)
    s, step, scale = scale_decode(steps, n)""",
               """    slim = len(code) == 6
    values = unpack_bytes(code[:5] if slim else code, torch.uint8, (-1, 128), bank)
    sparse = mask_decode(counts, n, mask, bank)
    s, step, scale = scale_decode(steps, n)
    side = (values, step, code[5]) if slim else (values, step)""")
    raw = swap(raw, "obj.params, counts, (side, step), sparse, (bank, ans[1]), offset[2]",
               "obj.params, counts, side, sparse, (bank, ans[1]), offset[2]")
    raw = swap(raw, """            (fields, (side, step)),
            (idx, detail, scale),""", """            (fields, side),
            (idx, detail, scale),""")
    return raw


def program():
    raw = (SOURCE / "compress.py").read_text()
    if sha256(raw.encode()).hexdigest() != CODE or sha256((SOURCE / "assets.pt").read_bytes()).hexdigest() != ASSET:
        raise ValueError("Expected the original asp_dynamic code and assets")
    # Match the delayed asp_d250 settings while changing the nominal rate.
    raw = swap(raw, '"""Parallel rANS and reuse of sparse rows.',
               '"""Conditional coding of a shared sketch at adaptive precision.')
    for old, new in (("residual_budget = 294", "residual_budget = 292"),
                     ("overhead = 500000", "overhead = 420000"),
                     ("field_gain = 1.", "field_gain = 0."),
                     ("knee = 0.33", "knee = 0.6"),
                     ("dynamic_gain=1.", "dynamic_gain = 0.8"),
                     ("spread = 0.55", "spread = 1.1"),
                     ("tail = 0.22", "tail = 0.55")):
        raw = swap(raw, "    " + old + "\n", "    " + new + "\n")
    return wire(entropy(sketch(raw)))


if __name__ == "__main__":
    materialize("asp_slim", program(), SOURCE / "assets.pt")
