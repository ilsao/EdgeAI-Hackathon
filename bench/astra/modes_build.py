"""Build an offline delayed-query codec from v13_exact and its frozen assets."""

import argparse
import hashlib
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
SUB = HERE.parents[1] / "highrate/submissions"
BASE = SUB / "v13_exact"
DEST = SUB / "asp_modes2"


def digest(data):
    return hashlib.sha256(data).hexdigest()


def change(text, old, new):
    if text.count(old) != 1:
        raise ValueError(f"expected one occurrence of {old!r}")
    return text.replace(old, new)


def take(text, start, end):
    i = text.index(start)
    return text[i:text.index(end, i)]


METHODS = r'''
    # All correction modes compete with keeping just the common prediction.
    target_ratio = 395
    probe_gain = 1.5
    replay_power = 1.0
    probe_power = 1.0
    prior_shrink = 0.50
    joint_bonus = 0.03
    upgrade = 0.0
    head_power = 0.50
    count_modes = False
    shortlist = 0.25
    fill = 7
    vfill = 1.0
    imp_w = 0.0
    dz_step = 0.35

    def trial(self, i, j, x, pred, pos):
        """Score and encode an entire group of candidate rows for all GQA heads."""
        p = self.params
        sl = slice(8*j, 8*j+8)
        book = p["values" if j else "keys"][i].float()
        basis = p["basis"][i, sl].float()
        rot = p["rotate"][i, sl].float()
        scale = p["scale"][i, sl].float()
        mean = p["mean"][i, sl].float()
        rows = pos.size(1)

        def rotate(t, inverse=False):
            if j:
                return t
            return rotary(t.flatten(0, 1), pos.flatten(), inverse).view(8, rows, 128)

        # Price after the same scalar-gain quantization and inverse projection
        # used by the decoder. Zero is reserved for an evicted correction.
        r = rotate(x - pred, True) - mean[:, None]
        raw = r @ basis
        z = (raw @ rot) / scale[:, None]
        _, groups, _, width = book.shape
        z = z[..., :groups*width].reshape(8, rows, width, groups).permute(0, 3, 1, 2)
        s = z @ book.transpose(-1, -2)
        s.mul_(2).sub_(book.square().sum(-1).unsqueeze(2))
        ix = s.argmax(-1)
        del s
        y = book.gather(2, ix[..., None].expand(-1, -1, -1, width))
        y = y.permute(0, 2, 3, 1).flatten(2)
        y = torch.nn.functional.pad(y, (0, 128-groups*width)) * scale[:, None]
        y = y @ rot.transpose(1, 2)
        gain = raw.norm(dim=2) / y.norm(dim=2).clamp_min(1e-6)
        gain = (96 * gain).round().clamp(1, 255)
        sym = (10 * (gain / 88).log2()).round().clamp(1, 15).byte()
        mag = (88 * torch.exp2(0.1 * sym.float())).round() / 96
        recovered = y @ p["inverse"][i, sl].float()
        pq = pred + rotate(recovered * mag[..., None] + mean[:, None])
        fill = self.vfill if j else 0.1 * self.fill
        low = pred * fill + rotate(mean[:, None].expand(-1, rows, -1))
        full = x.reshape(8, rows, 4, 32)
        step = (full.abs().amax(-1, True).clamp_min(1e-6) / 7).half()
        fine = ((full / step).round().clamp(-7, 7) * step).flatten(2)
        # Use the original metric as a prior when a synthetic probe does not
        # read this row. The projection acts on pre-RoPE coordinates.
        def error(t):
            return (rotate(x-t, True) @ basis).square().sum(-1)
        baseline = error(low).clamp_min(1e-8)
        frac = torch.stack([1 - error(t) / baseline for t in (pq, fine)], -1)
        return (low, pq, fine), ix.transpose(1, 2).byte(), sym, frac.clamp(-1, 1)

    def offers(self, kv, qs, side, rank, boost):
        """Evaluate five replacements against full attention, one layer at a time."""
        n = rank.size(2)
        device = rank.device
        w = min(n - 8, max(64, int(n * self.shortlist)))
        m = max(8, w // 4)
        heads = torch.arange(8, device=device)[:, None]
        rows = []
        for i, (((k, v), (kp, vp)), (q, z, suffix)) in enumerate(
            zip(zip(kv, predicted(self, side)), qs)
        ):
            k, v = k[0], v[0]
            logits = (q @ k.transpose(1, 2)).float() / 128**0.5
            logsum = torch.logaddexp(logits.logsumexp(-1), z)
            p = logits.sub_(logsum[..., None]).exp_()
            output = (p @ v.float()) + suffix * (z-logsum).exp()[..., None]
            strength = v.float().norm(dim=-1)
            peak = p.amax(1) * strength / strength.mean().clamp_min(1e-6) * boost
            peak[:, :4] = peak[:, -4:] = -1
            # Shortlist with both replay and independent future samples. The
            # shortlist has no effect on the number purchased per head.
            prio = rank[i] * boost
            first = prio.topk(w-m, sorted=False).indices
            second = peak.scatter(1, first, -2).topk(m, sorted=False).indices
            pos = torch.cat((first, second), 1).sort(1).values
            key, val = k[heads, pos].float(), v[heads, pos].float()
            kt, kc, kg, kf = self.trial(i, 0, key, kp[heads, pos], pos)
            vt, vc, vg, vf = self.trial(i, 1, val, vp[heads, pos], pos)
            del kp, vp
            prob = p.gather(2, pos[:, None].expand(-1, p.size(1), -1))
            del p, logits

            def dot(t):
                return output @ t.transpose(1, 2)

            # For a changed row, t=exp(l'-logZ), d=1-p+t and p'=t/d.
            # O'-O = (t-p)/d*(v-O) + p'*(v'-v). Expand the squared norm in
            # dot products to avoid materializing [head, probe, row, dim].
            vv = val.square().sum(2)[:, None] + output.square().sum(2, True) - 2*dot(val)
            def masses(knew):
                t = (q @ knew.bfloat16().transpose(1, 2)).float() / 128**0.5
                t = t.sub_(logsum[..., None]).clamp_max_(40).exp_()
                denom = (1 - prob + t).clamp_min_(1e-8)
                return t / denom, (t - prob) / denom
            def values(vnew):
                delta = vnew - val
                return delta.square().sum(2)[:, None], (val*delta).sum(2)[:, None] - dot(delta)
            def distortion(new, metric):
                norm, cross = metric
                new, diff = new
                loss = diff.square()*vv + new.square()*norm + 2*diff*new*cross
                return loss.clamp_min_(0).sum(1)
            a0, a1 = masses(kt[0]), masses(kt[1])
            b0, b1 = values(vt[0]), values(vt[1])
            base = distortion(a0, b0)
            loss = torch.stack([
                distortion(a1, b0), distortion(a0, b1), distortion(a1, b1),
                distortion(masses(kt[2]), values(vt[2])),
            ], 2)
            ratio = ((base[..., None] - loss) / base[..., None].clamp_min(1e-12)).clamp(-1, 1)
            # Replay extrapolates to future requests outside the finite sample.
            # The K and V improvements add in this calibrated diagonal prior.
            rk, rv = kf[..., 0], vf[..., 0]
            prior = torch.stack([rk, rv, rk+rv, kf[..., 1]+vf[..., 1]], 2) * 0.5
            rows.append((
                ((i*8 + heads)*n + pos).int(), kc, vc, kg, vg, prior, ratio,
                prio.gather(1, pos), peak.gather(1, pos),
            ))
        ids, kc, vc, kg, vg, prior, ratio, replay, future = [
            torch.cat([x.flatten(0, 1) for x in xs]) for xs in zip(*rows)
        ]
        def normalize(values, count, power):
            anchor = values.topk(min(len(values), count), sorted=False).values.min()
            return (values / anchor.clamp_min(1e-10)).clamp(0, 1e4).pow(power)[:, None]
        a = normalize(replay, n*14, self.replay_power)
        b = normalize(future, n//5, self.probe_power)
        # Shrink the noisy squared-error fractions towards a common prior.
        # Empirical probe residuals are unshrunk, including negative gains.
        anchor = prior.new_tensor([0.20, 0.20, 0.40, 0.96])
        prior = prior.lerp(anchor, self.prior_shrink)
        prior[:, 2] += self.joint_bonus
        benefit = a*prior + self.probe_gain*b*ratio
        # Discount the gain above the best lower-rate representation under
        # probe distribution shift. The archive prices stay unchanged.
        if self.upgrade > 0:
            pq = benefit[:, :3].amax(1).clamp_min(0)
            benefit[:, 3] = pq + self.upgrade * (benefit[:, 3] - pq)
        else:
            benefit[:, 3] = 0
        return benefit, (ids, kc, vc, kg, vg)

    def assign(self, benefit, capacity):
        """Maximize gain minus lambda times rate, with a free fallback per row."""
        # One union bitmap, one byte of gain flags, then just the selected
        # symbols. The bitmap rate is estimated here, checked exactly later.
        prices = benefit.new_tensor([9.65, 7.65, 15.65, 145.65])
        lo, hi = benefit.new_tensor(-24.0), benefit.new_tensor(30.0)
        def choice(price):
            val, idx = (benefit - prices*price).max(1)
            return torch.where(val > 0, idx + 1, 0), torch.where(val > 0, prices[idx], 0).sum()
        for _ in range(17):
            mid = 0.5 * (lo+hi)
            _, cost = choice(mid.exp2())
            lo, hi = torch.where(cost > capacity, mid, lo), torch.where(cost > capacity, hi, mid)
        return choice(hi.exp2())[0]

    def sparse(self, kv, offer, modes):
        n = kv[0][0].size(2)
        ids, kc, vc, kg, vg = offer
        take = modes > 0
        usek, usev = (modes == 1) | (modes == 3), (modes == 2) | (modes == 3)
        # With both nibbles zero, read the next INT4 row. With a zero
        # nibble for just one stream, predict it from the shared sketch.
        gains = ((kg*usek)*16 + vg*usev)[take].cpu()
        union = np.zeros(n*288, dtype=np.uint8)
        union[ids[take].cpu().numpy()] = 1
        bitmap = standardize_bytes(zlib.compress(np.packbits(union), 1))
        high = ids[modes == 4].long()
        sizes = torch.bincount(high // (8*n), minlength=36).tolist()
        rows = []
        for pair, idx in zip(kv, high.split(sizes)):
            h, pos = (idx // n) % 8, idx % n
            rows.append(torch.stack([x[0, h, pos] for x in pair], 1))
        x = torch.cat(rows).float().reshape(len(high), 2, 4, 32)
        scale = (x.abs().amax(-1, True).clamp_min(1e-6) / 7).half()
        code = ((x / scale).round().clamp(-7, 7) + 7).byte()
        detail = (code[..., ::2] + 16 * code[..., 1::2]).cpu()
        return bitmap, gains, kc[usek].cpu(), vc[usev].cpu(), detail, scale.cpu()

    def reconstruct(self, side, edges, sparse):
        n = len(side[0])
        bitmap, gains, kc, vc, fine, scale = sparse
        union = np.unpackbits(np.frombuffer(zlib.decompress(bitmap.numpy()), np.uint8))
        locations = np.flatnonzero(union)
        g = gains.numpy()
        detail = torch.from_numpy(locations[g == 0]).int()
        masks = np.zeros((36, 16, n), dtype=np.bool_)
        streams = []
        for j, (sym, codes) in enumerate(((g >> 4, kc), (g & 15, vc))):
            use = sym != 0
            idx = locations[use]
            masks[idx//(8*n), (idx//n)%8 + 8*j, idx % n] = True
            steps = np.searchsorted(idx, np.arange(289)*n)
            factor = (88 * torch.exp2(torch.from_numpy(sym[use]).cuda().float()*0.1)).round()/96
            pos = torch.from_numpy(idx % n).cuda()
            streams.append((steps, pos, codes.cuda(), factor))
        mask = torch.from_numpy(masks).cuda()
        pos = torch.arange(n, device="cuda")
        layers = []
        for i, (kp, vp) in enumerate(predicted(self, side)):
            mean = self.params["mean"][i, :, None].float()
            k = (0.1*self.fill*kp + rotary(mean[:8], pos)).bfloat16()
            v = (self.vfill*vp + mean[8:]).bfloat16()
            for j, (x, pred) in enumerate(((k, kp), (v, vp))):
                offsets, where, codes, gains = streams[j]
                for h in range(8):
                    a = 8*i + h
                    if offsets[a] == offsets[a+1]:
                        continue
                    sl = slice(offsets[a], offsets[a+1])
                    row = where[sl]
                    b = h + j*8
                    z = self.coordinates(i, b, self.groups[j], codes[sl])
                    y = (z @ self.params["inverse"][i, b].float()) * gains[sl, None] + mean[b]
                    if not j:
                        y = rotary(y, row)
                    x[h, row] = (pred[h, row] + y).bfloat16()
                x[:, :4], x[:, -4:] = edges[i, j, :, :4], edges[i, j, :, 4:]
            layers.append((k[None], v[None], torch.ones((1,8,n), device="cuda", dtype=torch.bool)))
        layers = adjust(layers, mask, self.params["adjust"])
        features = decode_features(components(self, (mask, side), layers), mask)
        middle = candidate(features, layers, self.params["adapter"], self.params["blend"])
        del layers
        out = channels(channel_parts(middle, mask), middle, self.params["channels"])
        if len(detail):
            self.overwrite(out, (detail, fine, scale))
        return out

    def finish(self, layers, offset):
        shift, scale = offset
        delta = shift.cuda().float() * scale.cuda()
        for i, (_, v, _) in enumerate(layers):
            v[0, :, 4:-4] = (v[0, :, 4:-4].float() + delta[i, :, None]).bfloat16()
        return calibrate(layers, stats(layers), self.params["affine"])

    @torch.inference_mode()
    def compress(self, kv, queries, info):
        n = kv[0][0].size(2)
        if n < 2048:
            return ("raw", [(k.clone(), v.clone()) for k,v in kv])
        ids = torch.as_tensor(info["input_ids"], device=kv[0][0].device).reshape(1, -1)
        scores = self.importance(kv, queries, info)
        qs = future_queries(self, kv, ids)
        rank = self.select(scores, self.head_power)
        cls = self.tclass[ids.flatten().cpu().clamp(0, len(self.tclass)-1)].cuda()
        boost = (1.0 + (cls != 0).float())
        side = encode(self, kv)
        benefit, offer = self.offers(kv, qs, side, rank, boost)
        del qs, rank
        edge = torch.stack([
            torch.stack([torch.cat([x[0,:,:4], x[0,:,-4:]], dim=1) for x in pair])
            for pair in kv
        ]).float()
        s = (edge.abs().amax(-1, True).clamp_min(1e-5) / 127).half()
        codes = (edge / s).round().clamp(-127,127).to(torch.int8)
        edges = (codes.float()*s).bfloat16()
        s = s.cpu()
        boundary = boundary_pack(codes.cpu(), self.params["center"], self.params["predictor"], n, s)
        # Reserve the actual entropy-coded size of the shared sketch. One
        # diagonal correction below changes this size slightly.
        sketch = nibble_encode(side[0], lanes=4096)
        limit = 147456*n // self.target_ratio
        room = limit - archive_size((sketch, side[1], boundary, s)) - 36*8*130 - 4608
        sparse = self.sparse(kv, offer, self.assign(benefit, max(0, room)))
        restored = self.reconstruct(side, edges, sparse)
        offset = torch.stack([
            v[0,:,4:-4].float().mean(1) - pair[1][0,:,4:-4].float().mean(1)
            for (_,v), pair in zip(kv, restored)
        ]) * 0.5
        scales = (offset.abs().amax(-1,True).clamp_min(1e-4) / 127).half()
        shift = (offset / scales).round().clamp(-127,127).to(torch.int8)
        offset = shift.cpu(), scales.cpu()
        restored = self.finish(restored, offset)
        dz = directions(self, kv, restored, scores)
        del restored, scores
        side = lloyd(normalized(self, side) + self.dz_step*dz)
        sketch = nibble_encode(side[0], lanes=4096)
        packet = (n, sketch, side[1], boundary, s, offset, sparse)
        # Reuse all tested modes and correct the measured archive size.
        # No second replay, model call or PQ search on a rate adjustment.
        for _ in range(3):
            excess = archive_size(packet) - limit
            if excess <= 0:
                break
            room = max(0, room - int(1.06 * excess) - 1024)
            sparse = self.sparse(kv, offer, self.assign(benefit, room))
            packet = (*packet[:-1], sparse)
        if self.count_modes:
            g = sparse[1].numpy()
            print("PQ-K / PQ-V / PQ-pair / INT4 rows per token",
                  [round(x.sum()/n, 3) for x in (
                      (g > 0) & ((g % 16) == 0), (g > 0) & (g < 16),
                      (g >= 16) & ((g % 16) != 0), g == 0)])
        return packet

    @torch.inference_mode()
    def decompress(self, packet):
        if packet[0] == "raw":
            return [(k,v,torch.ones(k.shape[:3], device=k.device, dtype=torch.bool)) for k,v in packet[1]]
        n, sketch, step, boundary, s, offset, sparse = packet
        side = nibble_decode(sketch, (n,128)), step
        codes = boundary_unpack(boundary, self.params["center"], self.params["predictor"], n, s)
        edges = (codes.cuda().float() * s.cuda()).bfloat16()
        return self.finish(self.reconstruct(side, edges, sparse), offset)
'''


def program(raw):
    # Retain v13's replay, frozen codebooks, nonlinear channel calibration,
    # and shared latent coding. Independent K and V masks must reach every
    # precision-sensitive decoder stage, including learned channel offsets.
    head = take(raw, '"""v13_exact.', "    def quantize(")
    head = change(head, "v13_exact.", "asp_modes2.")
    head = change(head, 'freq = asset.pop("freq")', 'asset.pop("freq")')
    head = change(head, '        self.params["enc"], self.params["dec"] = ans_tables(freq)\n', '')
    head = change(head, '    fill = 7\n    vfill = 1.0\n    gain = (1.0, 1.0)\n', '')
    head += take(raw, "    def overwrite(", "    def allocate(")
    decode = take(raw, "def features(", "def measure(")
    decode = change(decode, "mask[i, :, 4:-4]", "mask[i, j*8:(j+1)*8, 4:-4]")
    decode = change(decode, take(decode, "    bits = np.frombuffer(", "    pos = torch.arange(masks."), "    masks = packet[0]\n")
    decode = change(decode, "masks[i].repeat(2, 1)", "masks[i]")
    decode = change(decode, "mask[i].repeat(2, 1)", "mask[i]")
    probe = take(raw, "def future_queries(", "def sample_future(")
    probe = change(probe, "0, w, 3,", "0, w, 12,")
    probe = change(probe, "w - 12", "w - 4")
    probe = change(probe, "                parts[i].append((q, logits.logsumexp(-1)))",
                   """                suffix = logits.softmax(-1) @ cache.layers[i].values[0, :, n:].float()
                parts[i].append((q, logits.logsumexp(-1), suffix))""")
    probe = change(probe, "(torch.cat(u, 1), torch.cat(z, 1)) for u, z",
                   "(torch.cat(u, 1), torch.cat(z, 1), torch.cat(v, 1)) for u, z, v")
    edge = take(raw, "def standardize_bytes(", "def mask_tables(")
    edge = change(edge, take(edge, "    if len(chunks) == 3:", "    p[:, :, :, :3] = center"), "")
    helpers = (
        take(raw, "def stats(", "def signature(")
        + take(raw, "def normalized(", "def replace(")
        + take(raw, "def directions(", "def pack_bytes(")
        + edge
        + take(raw, "def nibble_model(", "def compact_wire(")
    )
    source = "\n\n".join((head, METHODS, decode, probe, helpers))
    compile(source, "compress.py", "exec")
    return source.encode()


def build(verify=False):
    names = ("compress.py", "assets.pt")
    files = {name: (BASE/name).read_bytes() for name in names}
    locked = json.loads((HERE.parent / "v13/v13_exact.json").read_bytes())
    assert {name: digest(data) for name, data in files.items()} == locked
    files["compress.py"] = program(files["compress.py"].decode())
    assert len(files["compress.py"]) <= 2**20 and len(files["assets.pt"]) <= 100 * 2**20
    for name, data in files.items():
        target = DEST / name
        if verify:
            assert target.read_bytes() == data, target
        elif not target.exists() or target.read_bytes() != data:
            DEST.mkdir(exist_ok=True)
            target.write_bytes(data)
    return {name: digest(data) for name, data in files.items()}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--verify", action="store_true")
    print(build(parser.parse_args().verify))
