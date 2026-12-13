"""Accelerate asp_nonlocal using a shared reconstruction and batched rANS.

No change to replay or PQ selection. The transformed packet uses more rANS
lanes and a single entropy path. Different compressed bytes are expected.
"""
from hashlib import sha256

from build import materialize, swap
from nonlocal_build import program as upstream


LOCK = "96254b61161a8440d9f1151d1a7903caff6d74ba85bc936e2359658bf73cdb93"


def cut(raw, start, stop, replacement):
    i = raw.index(start)
    j = raw.index(stop, i + len(start))
    return raw[:i] + replacement + raw[j:]


ENCODE = '''
    # When False, fit the transfer rule against the pre-refinement latent.
    # The default True retains the reference fitting order.
    postfit = True
    old_wire = False

    @torch.inference_mode()
    def compress(self, kv, queries, info):
        if kv[0][0].size(2) < 2048:
            return ("raw", [(k.clone(), v.clone()) for k, v in kv])
        payload, coeff = self.encode_packet(kv, queries, info, False)
        if self.old_wire:
            wire = self.repack((pack_wire(payload), None))
        else:
            wire = fast_wire(self, payload), None, "parallel"
        return wire, coeff

    def encode_packet(self, kv, queries, info, tight):
        ids = torch.as_tensor(info["input_ids"], device=kv[0][0].device).reshape(1, -1)
        groups = gram_groups(lexical_rows(ids))
        scores, side, residual = self.prepare(kv, queries, info)
        core = self.allocate(
            kv, scores, side, residual, scores.clone(), 0, 0, tight, ids, groups
        )
        del residual
        expanded = self.expand_rows(core)
        layers = self.unpack(core, expanded)
        offsets = torch.stack([
            v[0, :, 4:-4].float().mean(1) - item[1][0, :, 4:-4].float().mean(1)
            for (_, v), item in zip(kv, layers)
        ]) * self.smooth
        scale = (offsets.abs().amax(-1, True).clamp_min(1e-4) / 127).half()
        shift = (offsets / scale).round().clamp(-127, 127).to(torch.int8)
        payload = core, (shift.cpu(), scale.cpu())
        # Reuse finalize's output instead of rebuilding it from the packet.
        # Apply the rounded shifts in exactly the same order as recover().
        layers = self.shifted(layers, (shift, scale))
        for _ in range(self.iters):
            codes = normalized(self, payload[0][0][1])
            dz = directions(self, kv, layers, scores)
            payload = replace(payload, lloyd(codes + self.dz_step * dz))
            if self.postfit:
                del layers
                layers = self.recover(payload, expanded)
        coeff = transfer_rows(
            self, layers, payload[0][0][1] if self.postfit else side, coded_mask(payload),
            kv=kv, score=scores
        )
        # In development, fast=True can pass this logical payload directly
        # to decompress() without paying the wire coding cost.
        return payload, coeff

'''


EXPAND = '''
    @torch.inference_mode()
    def recover(self, payload, expanded=None):
        core, adjust = payload
        return self.shifted(self.unpack(core, expanded), adjust)

    def shifted(self, layers, adjust):
        shift, scale = adjust
        offset = shift.cuda().float() * scale.cuda() * self.recenter
        for i, (_, v, _) in enumerate(layers):
            v[0, :, 4:-4] = (v[0, :, 4:-4].float() + offset[i, :, None]).bfloat16()
        return self.affine(layers)

    def expand_rows(self, payload):
        # During compression the PQ indices and gains do not change when
        # the shared sketch is refined. Keep the unshifted rows locally.
        ((fields, side), extra) = payload
        gains = standardize_bytes(zlib.decompress(fields[-1].numpy()))

        def expand(g):
            return (88 * torch.exp2(g.float() * 0.1)).round().byte()

        mask = np.unpackbits(np.frombuffer(zlib.decompress(fields[3].numpy()), dtype=np.uint8))
        n = len(side[0])
        count = np.asarray(fields[0], dtype=np.int32).reshape(-1)
        boundaries = np.cumsum(count.reshape(36, 8).sum(1))
        where = torch.from_numpy(np.flatnonzero(mask)).cuda()
        starts = torch.from_numpy(np.cumsum(count) - count).cuda()
        pos = torch.arange(len(where), device=where.device) - starts[where // n] + 4
        edge = (fields[1].cuda().float() * fields[2].cuda()).bfloat16()
        rows = self.restore((*fields[:-1], expand(gains // 16), expand(gains % 16)))
        full = torch.from_numpy(mask.reshape(36, 8, n)).cuda().bool()
        active = []
        start = 0
        for i, (k, v, m) in enumerate(rows):
            stop = int(boundaries[i])
            h = (where[start:stop] // n) % 8
            t = where[start:stop] % n
            row = pos[start:stop]
            active.append((h, t, k[0, h, row], v[0, h, row]))
            start = stop
        return edge, full, active

    def unpack(self, payload, expanded=None):
        ((fields, side), extra) = payload
        if expanded is None:
            expanded = self.expand_rows(payload)
        edge, mask, active = expanded
        layers = []
        n = side[0].size(0)
        pos = torch.arange(n, device="cuda")
        visible = torch.ones(1, 8, n, device="cuda", dtype=torch.bool)
        for i, (kp, vp) in enumerate(predicted(self, side)):
            h, t, kr, vr = active[i]
            mean = self.params["mean"][i, :, None].float()
            k = (self.fill * 0.1 * kp + rotary(mean[:8], pos)).bfloat16()
            v = (self.vfill * vp + mean[8:]).bfloat16()
            for j, (x, low, high) in enumerate(((k, kp, kr), (v, vp, vr))):
                x[h, t] = (high.float() + low[h, t]).bfloat16()
                x[:, :4] = edge[i, j, :, :4]
                x[:, -4:] = edge[i, j, :, -4:]
            layers.append((k[None], v[None], visible.clone()))
        positions = mask.clone()
        positions[:, :, :4] = positions[:, :, -4:] = True
        layers = adjust(layers, positions, self.params["adjust"])
        features = decode_features(components(self, (fields, side), layers), mask)
        adjusted = candidate(features, layers, self.params["adapter"], self.params["blend"])
        layers = channels(channel_parts(adjusted, mask), adjusted, self.params["channels"])
        return self.overwrite(layers, extra)

'''


WIRE = '''

def fast_wire(obj, payload):
    """Seed a wide rANS stream with the raw per-document INT8 shifts.

    Charge every final state and encoded word once. Edge, bitmap and
    latent passes reuse the same state bank and are decoded in reverse.
    """
    ((fields, (code, step)), (idx, detail, scale)), (shift, shift_scale) = payload
    counts, edge, s, mask, k, v, gains = fields
    n = len(code)
    lanes = 16384 if n > 8192 else 8192
    raw = shift.contiguous().view(torch.uint8).flatten()
    ans, table = copy_encode(obj.params, fields, (code, step), raw[:2 * lanes])
    bank = ans[0]
    offset = (False, raw[2 * lanes:].clone()), shift_scale, table
    gaps = torch.cat([idx[:1], idx[1:] - idx[:-1]])
    indexes = standardize_bytes(zlib.compress(gaps.numpy(), 1))
    steps = scale_encode(s, step, scale)
    pred = boundary_prediction(obj.params["predictor"], n, s)
    delta = edge[:, :, :, :3] - obj.params["center"]
    left = tuple((True, best_compress(delta[:, j])) for j in range(2))

    def handoff(data):
        state = data[-2]
        bank[:len(state)].copy_(state)
        return (*data[:-2], len(state), data[-1])

    marked = handoff(edge_encode(edge, pred, edge_laws(), bank))
    sparse = handoff(quick_bitmap(counts, n, mask, bank))
    latent = handoff(latent_encode(code, lanes=lanes, bank=bank))
    return (counts, (*left, marked), sparse, ans, steps, n, latent,
            indexes, (False, detail), offset)


def quick_bitmap(counts, n, mask, bank):
    # Process all token positions concurrently, one range update per head.
    rows = np.array(counts).reshape(-1)
    perm = rows.argsort(kind="stable")
    bits = np.unpackbits(np.frombuffer(zlib.decompress(mask.numpy()), np.uint8))
    x = torch.from_numpy(bits.reshape(288, n)[perm]).cuda()
    remain = x.flip(0).cumsum(0, dtype=torch.int32).flip(0)
    degrees = remain.long()
    histogram = torch.zeros(288, 289, device="cuda", dtype=torch.int32)
    histogram.scatter_add_(1, degrees, torch.ones_like(remain))
    hist = histogram.cpu().numpy()
    heights = np.arange(288, 0, -1, dtype=np.int64)
    positive = np.arange(289, dtype=np.float64)[None, :]
    negative = (heights[:, None] - positive).clip(min=0)
    lo = np.full(288, 1, dtype=np.int64)
    hi = np.full(288, 65534, dtype=np.int64)
    for _ in range(16):
        mid = (lo + hi) // 2
        w = mid[:, None] * positive
        p = w / (w + (65535 - mid[:, None]) * negative)
        choose = (p * hist).sum(1) >= rows[perm]
        hi = np.where(choose, mid, hi)
        lo = np.where(choose, lo, mid + 1)
    model = torch.from_numpy(mask_model(hi, heights)).cuda()
    prob = model.gather(1, degrees)
    freq = torch.where(x.bool(), prob, 4096 - prob).long()
    start = torch.where(x.bool(), 4096 - prob, 0)
    state = bank[:n].cuda().long() & 4294967295
    stream = torch.empty_like(start)
    for j in range(287, -1, -1):
        f = freq[j]
        emit = state >= (f << 20)
        stream[j] = torch.where(emit, state & 65535, -1)
        u = torch.where(emit, state >> 16, state)
        q = u // f
        state = (q << 12) + u - q * f + start[j]
    info = np.concatenate([hi, remain[0].cpu().numpy()]).astype(np.uint16)
    meta = info.view(np.uint8).reshape(-1, 2).T.copy()
    return (1, standardize_bytes(zlib.compress(meta, 1)),
            state.int().cpu(), stream[stream >= 0].short().cpu())


def quick_unbitmap(counts, n, packet, bank):
    _, meta, lanes, words = packet
    rows = np.array(counts).reshape(-1)
    perm = rows.argsort(kind="stable")
    height = np.arange(288, 0, -1, dtype=np.int64)
    hints = np.frombuffer(zlib.decompress(meta.numpy()), dtype=np.uint8)
    info = hints.reshape(2, -1).T.copy().view(np.uint16).flatten()
    tables = torch.from_numpy(mask_model(info[:288], height)).cuda()
    remain = torch.from_numpy(info[288:].astype(np.int64)).cuda()
    state = bank[:lanes].cuda().long() & 4294967295
    stream = torch.nn.functional.pad(words.cuda().int() & 65535, (1, 1))
    at = torch.zeros((), device=state.device, dtype=torch.int32)
    out = torch.empty((288, n), device=state.device, dtype=torch.uint8)
    for k, i in enumerate(perm):
        t = 4096 - tables[k, remain]
        m = state.int() & 4095
        bit = m >= t
        out[int(i)] = bit
        remain -= bit.long()
        f = torch.where(bit, 4096 - t, t)
        u = (state >> 12) * f + m - t * bit
        need = u < 65536
        rank = torch.cumsum(need, 0, dtype=torch.int32)
        state = torch.where(need, (u << 16) + stream[at + rank], u)
        at = at + rank[-1]
    bank[:lanes].copy_(state.int().cpu())
    return standardize_bytes(zlib.compress(np.packbits(out.cpu().numpy()), 1))

'''


def original():
    raw = upstream()
    if sha256(raw.encode()).hexdigest() != LOCK:
        raise ValueError("Unexpected asp_nonlocal source")
    raw = swap(raw, "Nonlocal means over sparse correction rows.", "Parallel rANS and reuse of sparse rows.")
    raw = cut(raw, "    @torch.inference_mode()\n    def compress(",
              "    @torch.inference_mode()\n    def decompress(", ENCODE)
    raw = swap(raw, "        payload = self.inner_packet(wire)",
               "        payload = wire if len(wire) == 2 and wire[1] is not None else self.inner_packet(wire)")
    raw = cut(raw, "    @torch.inference_mode()\n    def recover(", "    def pack(", EXPAND)
    raw = swap(raw, "    lanes = 1024\n    freq = freq_table",
               "    lanes = 8192 if bank is not None and len(bank) >= 8192 else 1024\n    freq = freq_table")
    raw = swap(raw, "        return decode_bitmap(counts, n, mask, bank)",
               "        if isinstance(mask[2], int) and mask[2] == n:\n"
               "            return quick_unbitmap(counts, n, mask, bank)\n"
               "        return decode_bitmap(counts, n, mask, bank)")
    return raw + WIRE




VECTOR = '''
    def expand_rows(self, payload):
        """Restore active rows as dense blocks of 128 positions per head."""
        if not self.batch_pq:
            return self.serial_rows(payload)
        ((fields, side), _) = payload
        counts, edge, step, packed, kc, vc, encoded = fields
        gains = standardize_bytes(zlib.decompress(encoded.numpy()))

        def scale(g):
            return (88 * torch.exp2(g.float() * 0.1)).round().byte().cuda()

        bits = np.unpackbits(np.frombuffer(zlib.decompress(packed.numpy()), np.uint8))
        index = torch.from_numpy(np.flatnonzero(bits)).cuda()
        active = torch.from_numpy(bits.reshape(36, 8, -1)).cuda().bool()
        n = active.size(2)
        plan = pq_plan(counts, index.device)
        positions = index % n
        raw = []
        for j, code in enumerate((kc, vc)):
            padpos, unpad, heads = plan
            symbols = code.cuda()[padpos]
            norm = scale(gains // 16 if j == 0 else gains % 16)[padpos]
            parts = []
            for row, chunk, mag in zip(heads.split(128), symbols.split(128), norm.split(128)):
                z = pq_coordinates(self, row, j, chunk)
                layer = row // 8
                slot = row % 8 + 8 * j
                x = (z @ self.params["inverse"][layer, slot].float()) * (mag.float()[:, :, None] / 96)
                parts.append(x + self.params["mean"][layer, slot, None])
            x = torch.cat(parts).flatten(0, 1)[unpad]
            if j == 0:
                x = rotary(x, positions)
            raw.append(x.bfloat16())
        sizes = [sum(row) for row in counts]
        pieces = list(zip(
            ((index // n) % 8).split(sizes), positions.split(sizes),
            raw[0].split(sizes), raw[1].split(sizes)
        ))
        edges = (edge.cuda().float() * step.cuda()).bfloat16()
        return edges, active, pieces

    def pack(self, kv, scores, rows):
        if not self.batch_pq:
            return self.serial_pack(kv, scores, rows)
        n = scores.size(2)
        idx = scores.flatten().topk(rows, sorted=False).indices.sort().values
        mask = torch.zeros_like(scores.flatten(), dtype=torch.bool)
        mask[idx] = True
        counts = mask.view_as(scores).sum(-1).tolist()
        plan = pq_plan(counts, idx.device)
        edge, gathered = [], []
        for pair, ids in zip(kv, idx.split([sum(row) for row in counts])):
            edge.append(torch.stack([torch.cat([x[0, :, :4], x[0, :, -4:]], 1) for x in pair]))
            h, t = (ids // n) % 8, ids % n
            gathered.append(torch.stack([x[0, h, t] for x in pair], 1))
        fields = [None] * 4
        picked = torch.cat(gathered)
        for j in range(2):
            padpos, unpad, heads = plan
            real = rotary(picked[:, j], idx % n, True) if not j else picked[:, j].float()
            blocks = real[padpos]
            codes, gains = [], []
            for row, chunk in zip(heads.split(128), blocks.split(128)):
                layer = row // 8
                slot = row % 8 + 8 * j
                p = self.params
                raw = (chunk - p["mean"][layer, slot, None]) @ p["basis"][layer, slot].float()
                y = (raw @ p["rotate"][layer, slot].float()) / p["scale"][layer, slot, None]
                book = p["values" if j else "keys"][layer, row % 8].float()
                b, groups, _, width = book.shape
                q = y[:, :, :width * groups].reshape(b, -1, width, groups).permute(0, 3, 1, 2)
                bias = book.square().sum(-1)[:, :, None]
                sym = (2 * (q @ book.transpose(-1, -2)) - bias).argmax(-1).transpose(1, 2)
                approx = pq_coordinates(self, row, j, sym)
                gain = (raw.norm(dim=2) / approx.norm(dim=2).clamp_min(1e-6)).pow(self.gain[j])
                codes.append(sym.byte())
                gains.append((gain * 96).round().clamp(1, 255).byte())
            fields[j] = torch.cat(codes).flatten(0, 1)[unpad].cpu()
            fields[j+2] = torch.cat(gains).flatten()[unpad].cpu()
        edges = torch.stack(edge).float()
        step = (edges.abs().amax(-1, keepdim=True).clamp_min(1e-5) / 127).half()
        codes = (edges / step).round().clamp(-127, 127).to(torch.int8)
        packed = standardize_bytes(zlib.compress(np.packbits(mask.cpu().numpy()), 1))
        return counts, codes.cpu(), step.cpu(), packed, *fields

'''


BATCH_HELPERS = '''

def pq_plan(counts, device, width=128):
    """Right-pad each head separately without interleaving its coded rows."""
    sizes = np.array(counts).flatten()
    tiles = (sizes + width - 1) // width
    heads = torch.from_numpy(np.repeat(np.arange(288), tiles)).to(device)
    shift = np.cumsum(tiles * width - sizes) - (tiles * width - sizes)
    padded = torch.arange(len(heads) * width, device=device).view(-1, width)
    padded = padded - torch.from_numpy(shift).to(device)[heads, None]
    total = int(sizes.sum())
    compact = torch.arange(total, device=device) + torch.from_numpy(np.repeat(shift, sizes)).to(device)
    return padded.clamp_max_(total - 1), compact, heads


def pq_coordinates(obj, heads, j, syms):
    params = obj.params
    layer = heads // 8
    slot = heads % 8 + 8 * j
    book = params["values" if j else "keys"][layer, heads % 8]
    idx = syms.transpose(1, 2).long().unsqueeze(-1).expand(-1, -1, -1, book.size(-1))
    z = book.gather(2, idx).permute(0, 2, 3, 1).flatten(2)
    raw = torch.nn.functional.pad(z.float(), (0, 128 - z.size(2))) * params["scale"][layer, slot, None]
    return raw @ params["rotate"][layer, slot].float().transpose(1, 2)


def gram_groups(labels):
    # A sorted pair of L-gram IDs gives the same equivalence relation and
    # row order as sorting the original 2L-gram token tuples lexicographically.
    groups = [labels.long()]
    n = len(labels)
    for width in (1, 2, 4, 8):
        prev = groups[-1].numpy()
        key = np.pad(prev[:-width] + 1, (width, 0)) * (n + 1) + prev
        _, index = np.unique(key, return_inverse=True)
        groups.append(torch.from_numpy(index.reshape(-1)).long())
    return torch.stack(groups).cuda()
'''


def batched(raw):
    raw = swap(raw, "    postfit = True", "    postfit = True\n    batch_pq = True")
    raw = swap(raw, "    def expand_rows(self, payload):", VECTOR + "    def serial_rows(self, payload):")
    raw = swap(raw, "\n    def pack(self, kv, scores, rows):\n        flat = ",
               "\n    def serial_pack(self, kv, scores, rows):\n        flat = ")
    raw = cut(raw, "\ndef gram_groups(labels):", "\ndef share_budget(", "")
    return raw + BATCH_HELPERS




SWIFT_FILTERS = '''
        # Encoder-only fits may use a reduced calibration pipeline. At
        # decoding time expanded=None selects the independent output policy.
        bits = self.fit_filters if fitting else self.output_filters
        if bits & 1:
            positions = mask.clone()
            positions[:, :, :4] = positions[:, :, -4:] = True
            layers = adjust(layers, positions, self.params["adjust"])
        if bits & 2:
            parts = components(self, (fields, side), layers)
            features = decode_features(parts, mask) if bits & 4 else ((*item, None) for item in parts)
            layers = candidate(features, layers, self.params["adapter"], self.params["blend"])
        if bits & 8:
            layers = channels(channel_parts(layers, mask), layers, self.params["channels"])
        return self.overwrite(layers, extra)

'''


def swift(raw):
    """Tune entropy and calibration separately. All source edits are local."""
    raw = swap(raw, "    postfit = True", """    postfit = False
    # Independent filter flags. 1 = head gain, 2 = low/high blending,
    # 4 = learned adapter within blending, 8 = per-channel correction.
    # Full v13 filter settings are 15 for both passes.
    fit_filters = 3
    output_filters = 15
    batch_encode = True
    batch_restore = True
    # This switch changes rate and runtime only, not decoded values.
    copy_codes = True""")
    raw = swap(raw, "    def unpack(self, payload, expanded=None):",
               "    def unpack(self, payload, expanded=None):\n        fitting = expanded is not None")
    raw = swap(raw, "        if not self.batch_pq:\n            return self.serial_rows",
               "        if not (self.batch_pq and self.batch_restore):\n            return self.serial_rows")
    raw = swap(raw, "        if not self.batch_pq:\n            return self.serial_pack",
               "        if not (self.batch_pq and self.batch_encode):\n            return self.serial_pack")
    raw = cut(raw, "        positions = mask.clone()", "    def serial_pack(self, kv, scores, rows):", SWIFT_FILTERS)
    raw = swap(raw, "        m = feat.float() @ params[i].reshape(16, feat.size(-1), -1)\n        a, b = m.chunk(2, -1)\n", "")
    raw = swap(raw, "        adapted = 0.09 * torch.where(sel[:, :, None], b, a).tanh()", """        adapted = 0.0
        if feat is not None:
            m = feat.float() @ params[i].reshape(16, feat.size(-1), -1)
            a, b = m.chunk(2, -1)
            adapted = 0.09 * torch.where(sel[:, :, None], b, a).tanh()""")
    raw = swap(raw, "    lanes = 4096\n    rows, _, pad",
               "    lanes = 4096 if initial is None else len(initial) // 2\n    rows, _, pad")
    raw = swap(raw, "    ans, table = copy_encode(obj.params, fields, (code, step), raw[:2 * lanes])",
               """    if obj.copy_codes:
        ans, table = copy_encode(obj.params, fields, (code, step), raw[:2 * lanes])
    else:
        ans = ans_encode(counts, k, v, gains, obj.params["enc"], raw[:2 * lanes])
        table = True""")
    # The copy alphabet needs the 64 nearest causal neighbors. A signed
    # 32-bit sort key can encode the positive dot product and 14 position bits.
    # Negative similarities are rejected by the reference on both sides.
    raw = swap(raw, "        order.append(((y.long() << 16) + idx).topk(64, dim=1).values)",
               """        if n <= 16384:
            rank = (y.int().clamp_min(-1) - 131072) * 16384 + idx.int()
            top = rank.topk(64, dim=1).values
            order.append(((top.long() >> 14) + 131072) * 65536 + (top & 16383))
        else:
            order.append(((y.long() << 16) + idx).topk(64, dim=1).values)""")
    return raw
def program(version=1):
    raw = original()
    if sha256(raw.encode()).hexdigest() != "139d36c6cc4f9906296eed0b1939021991575059625e6fc51c43cb9efc16c674":
        raise ValueError("Unexpected quick v1 source")
    if version == 1:
        return raw
    return swift(batched(raw)) if version == 3 else batched(raw)


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--batch", action="store_true", help="Build asp_batch with batched PQ kernels")
    parser.add_argument("--swift", action="store_true", help="Build asp_swift with configurable reconstruction filters")
    args = parser.parse_args()
    if args.swift:
        materialize("asp_swift", program(3))
    elif args.batch:
        materialize("asp_batch", program(2))
    else:
        materialize("asp_quick", program())

