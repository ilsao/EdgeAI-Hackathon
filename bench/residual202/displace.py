"""Sparse residual refresh using actual serialized size as the limit."""

import torch
from compact import flatten_fields
from fd import size
from fd import size as archive_size


def residual_priority(obj, kv, layers, local, eligible, paired):
    # Rows are sorted by estimated reading importance times the size of
    # the error relative to a typical vector in that head.
    replay = obj.select(local, 0.5).clamp_min(0.0)
    strength = []
    for (key, val), (k, v, _) in zip(kv, layers, strict=True):

        def ratio(x, y):
            r = x[0].float() - y[0].float()
            std = x[0, :, 4:-4].float().var(1).mean(1, True).clamp_min(1e-8).sqrt()
            return r.abs().mean(-1) / std

        value = ratio(val, v)
        key_error = ratio(key, k) if paired else torch.zeros_like(value)
        strength.append(torch.stack((value, key_error), 2))
    score = replay[:, :, :, None] * torch.stack(strength).clamp_max(3.0)
    score[:, :, :, 1] *= 0.70
    score.masked_fill_(~eligible[:, :, :, None], -1.0)
    if not paired:
        score[:, :, :, 1] = -1.0
    return score


def residual_scale(d, bits):
    if bits == 1:
        s = d.abs().mean(-1, True).half().clamp_min(1e-7)
        code = (d > 0).byte()
        b = code.reshape(len(d), 16, 8)
        packed = (
            b[..., 0]
            + 2 * b[..., 1]
            + 4 * b[..., 2]
            + 8 * b[..., 3]
            + 16 * b[..., 4]
            + 32 * b[..., 5]
            + 64 * b[..., 6]
            + 128 * b[..., 7]
        )
    else:
        s = (d.abs().mean(-1, True) * 0.6).clamp_min(1e-7)
        for _ in range(4):
            q = torch.where(
                d >= 0,
                torch.where(d > 2 * s, 3.0, 1.0),
                torch.where(d < -2 * s, -3.0, -1.0),
            )
            s = ((d * q).sum(-1, True) / q.square().sum(-1, True)).clamp_min(1e-7)
        s = s.half().clamp_min(1e-7)
        c = (d / s.float() / 2 + 2).floor().clamp(0, 3).byte().reshape(len(d), 32, 4)
        packed = c[..., 0] + 4 * c[..., 1] + 16 * c[..., 2] + 64 * c[..., 3]
    return s.cpu(), packed.cpu()


def residual_encode(kv, layers, order, bits):
    n = layers[0][0].size(2)
    ix = order.sort().values
    pos = ix // 2
    counts = torch.bincount(pos // (8 * n), minlength=36).tolist()
    errors = []
    for (key, val), (k, v, _), ids in zip(kv, layers, ix.split(counts), strict=True):
        h = ((ids // 2) // n) % 8
        t = (ids // 2) % n
        x = key[0, h, t].float() - k[0, h, t].float()
        y = val[0, h, t].float() - v[0, h, t].float()
        errors.append(torch.where((ids % 2).bool()[:, None], x, y))
    s, code = residual_scale(torch.cat(errors), bits)
    gaps = torch.diff(ix, prepend=ix.new_zeros(1)).cpu()
    small = gaps.clamp_max(255).byte()
    big = gaps[gaps >= 255].int()
    return small, big, s, code


def residual_apply(layers, side):
    small, big, s, code = side
    diff = small.long()
    diff[small == 255] = big.long()
    index = diff.cumsum(0)
    n = layers[0][0].size(2)
    counts = torch.bincount(index // (16 * n), minlength=36).tolist()
    pos = index.cuda()
    bits = code.size(1) // 16
    shift = torch.arange(0, 8, bits, device="cuda")
    raw = ((code.cuda()[:, :, None] >> shift) & ((1 << bits) - 1)).flatten(1)
    delta = (raw.float() * 2 - ((1 << bits) - 1)) * s.cuda()
    for (key, val, _), ids, d in zip(
        layers, pos.split(counts), delta.split(counts), strict=True
    ):
        # Positions can be repeated across fields. Use disjoint writes.
        for field, x in enumerate((val, key)):
            m = (ids % 2) == field
            ix = ids[m] // 2
            h = (ix // n) % 8
            t = ix % n
            x[0, h, t] = (x[0, h, t].float() + d[m]).bfloat16()
    return layers


def residual_store(kv, layers, wire, scores, limit, bits):
    plain = flatten_fields(wire)
    base = archive_size(plain)
    room = limit - base
    if room < 8192:
        return plain
    width = 16 * bits + 3
    cap = min((room - 512) // width, int((scores > 0).sum()))
    if not cap:
        return plain
    order = scores.flatten().topk(cap, sorted=True).indices
    for _ in range(4):
        if cap <= 0:
            break
        side = residual_encode(kv, layers, order[:cap], bits)
        stream = flatten_fields((*wire, side))
        overflow = archive_size(stream) - limit
        if overflow <= 0:
            return stream
        cap -= (overflow + width + 256) // width
    return plain


def refresh(obj, kv, live, local, data, packet, kinds):
    g = obj.finalize.__globals__
    n = kv[0][0].size(2)
    group = g["groups"](data)
    # Only interior quantized or sketched rows. Existing precise rows stay untouched.
    active = None
    priority = None
    base = size(flatten_fields(packet))
    for name in kinds:
        if name == "consistent":
            yield name, live, base, {}
            continue
        with_keys = name in ("dual", "binary")
        if priority is None or active != with_keys:
            priority = residual_priority(obj, kv, live, local, group != 2, with_keys)
            active = with_keys
        threshold = 1830 if name == "light" else 1754
        bits = 1 if name == "binary" else 2
        stream = residual_store(
            kv, live, packet, priority, 1474560 * n // threshold, bits
        )
        cost = size(stream)
        assert cost * 1750 <= n * 1474560
        from compact import expand_fields

        decoded = expand_fields(stream)
        if len(decoded) == 3:
            yield name, live, cost, {"fits": 0, "bytes": 0, "changed": 0}
        else:
            side = decoded[3]
            layers = residual_apply(
                [(k.clone(), v.clone(), m) for k, v, m in live], side
            )
            yield (
                name,
                layers,
                cost,
                {"fits": 1, "bytes": cost - base, "changed": len(side[0]) / n},
            )
            del layers


def options(obj, kv, q, ids, names):
    memo = []
    prior = obj.importance

    def save(*args):
        memo.append(prior(*args))
        return memo[-1]

    obj.importance = save
    try:
        packet = obj.compress(kv, q, {"input_ids": ids, "context_length": ids.numel()})
    finally:
        obj.importance = prior
    live = obj.decompress(packet)
    if packet[2]:
        for key in names:
            yield key, live, size(flatten_fields(packet)), {}
        return
    data = obj.inner_packet(packet)
    yield from refresh(obj, kv, live, memo[0], data, packet, names)
