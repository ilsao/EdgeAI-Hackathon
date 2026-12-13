"""Per-stream compensation for logit distortion and value error."""

import sys

import numpy as np
import torch
from latent import weighted
from panel176 import size
from pooldev import inner, reference, run
from study185 import fallback_weight


def distortion(layers, kv, groups):
    keyloss = []
    valloss = []
    error = []
    mass = []
    impact = []
    for (k, v, _), (key, value), (q, z) in zip(layers, kv, groups):

        def prob(x, q=q, z=z):
            a = (q @ x[0].transpose(1, 2)).float() / 128**0.5
            return (a - torch.logaddexp(a.logsumexp(-1), z)[:, :, None]).exp()

        a = prob(key)
        b = prob(k)
        sq = (a - b).square().sum(1)
        weight = (a.square().sum(1) + b.square().sum(1)) * 0.5
        orig = value[0].float()
        cur = v[0].float()
        dist = (cur - orig).square().sum(-1)
        norm = (cur.square().sum(-1) + orig.square().sum(-1)) * 0.5
        energy = (sq * norm + dist * weight).sqrt()
        energy[:, :4] = energy[:, -4:] = 0
        keyloss.append((sq * norm).sqrt())
        valloss.append((weight * dist).sqrt())
        error.append(energy)
        mass.append(torch.maximum(a.amax(1), b.amax(1)) * norm.sqrt())
        impact.append((dist + 0.01 * norm).sqrt() * weight.sqrt())
    return (
        torch.stack(error),
        torch.stack(mass),
        torch.stack(keyloss),
        torch.stack(valloss),
    )


def single_stream(rec, kv, priority, count):
    n = priority.size(-1)
    rank = priority.clone()
    rank[..., :4] = rank[..., -4:] = -1
    take = count * 288 * 74 // 40
    idx = rank.flatten().topk(take, sorted=False).indices.sort().values
    rows = torch.bincount(idx // (n * 8), minlength=72).tolist()
    h, p = (idx // n) % 8, idx % n
    splits = []
    start = 0
    for i, length in enumerate(rows):
        sl = slice(start, start + length)
        j, t = divmod(i, 2)
        splits.append(
            kv[j][t][0, h[sl], p[sl]].float() - rec[j][t][0, h[sl], p[sl]].float()
        )
        start += length
    x = torch.cat(splits).reshape(take, 4, 32)
    step = x.square().mean(-1, True).sqrt().clamp_min(1.0e-6)
    for _ in range(4):
        q = (x / step + 1.5).round().clamp(0, 3) - 1.5
        step = ((x * q).sum(-1, True) / q.square().sum(-1, True)).clamp_min(1.0e-7)
    # Four independent logarithmic steps in a byte each, with a shared offset.
    level = step.log2()
    top = level.amax().half()
    scale = ((top.float() - level) * 12).round().clamp(0, 255).byte()
    step = torch.exp2(top.float() - scale.float() / 12)
    q = (x / step + 1.5).round().clamp(0, 3).byte()
    return (
        idx.int().cpu(),
        (q[..., 0::4] + 4 * q[..., 1::4] + 16 * q[..., 2::4] + 64 * q[..., 3::4]).cpu(),
        scale.cpu(),
        float(top),
    )


def single_add(layers, block):
    ix, code, scale, top = block
    n = layers[0][0].size(2)
    ends = np.searchsorted(ix.numpy(), np.arange(73) * 8 * n)
    idx = ix.cuda().long()
    h, p = (idx // n) % 8, idx % n
    v = code.cuda()
    q = torch.stack([v % 4, (v // 4) % 4, (v // 16) % 4, v // 64], -1).flatten(-2)
    step = torch.exp2(top - scale.cuda().float() / 12)
    delta = ((q.float() - 1.5) * step).flatten(-2)
    for i, pair in enumerate(layers):
        for t, x in enumerate(pair[:2]):
            sl = slice(ends[2 * i + t], ends[2 * i + t + 1])
            x[0, h[sl], p[sl]] = (x[0, h[sl], p[sl]].float() + delta[sl]).bfloat16()
    return layers


def priority(errors, power, key, peak):
    err, mag, ek, ev = errors
    factor = err.mean(-1, True).clamp_min(1.0e-8) ** power
    pair = torch.stack([ek * key, ev], 1) / factor[:, None]
    if peak:
        pair = pair.clamp_min(0).pow(1 - peak) * mag[:, None].pow(peak)
    return pair


def variants(old, obj, kv, q, ids, row):
    g = obj.finalize.__globals__
    core, wire, rec, probe, score, count = inner(old, obj, kv, q, ids, row)
    ref, b = reference(obj, kv, wire, rec, score, count)
    yield "lift185", ref, b, {}
    del ref
    errors = distortion(rec, kv, probe)
    for name, pow1, key, peak in [
        ("single", 0.5, 1.0, 0),
        ("smix", 0.5, 1.0, 0.5),
        ("keys", 0.5, 2.0, 0),
        ("values", 0.5, 0.5, 0),
    ]:
        rank = priority(errors, pow1, key, peak)
        block = single_stream(rec, kv, rank, count)
        out = single_add([(x.clone(), y.clone(), m) for x, y, m in rec], block)
        cost = size((wire, block, False))
        yield name, out, cost, {}
        del out, block
    scores = obj.select(row["scores"].cuda(), 0.5).float().clamp_min(0)
    w = (scores / scores.mean((0, 1), True).clamp_min(1.0e-10)).clamp(0.05, 60)
    raw = g["normalized"](obj, core[0][0][1])
    data = g["replace"](core, g["lloyd"](raw + 0.35 * weighted(obj, kv, rec, w)))
    wire = g["wire185"](obj, data)
    slots = fallback_weight(ids.numel(), wire)
    out = obj.recover(data)
    score2 = g["pair_options"](out, kv, probe)["balanced"]
    block = g["compact_pair"](out, kv, score2, slots)
    yield "high", g["compact_add"](out, block), size((wire, block, False)), {}


if __name__ == "__main__":
    run(sys.argv[1], int(sys.argv[2]), variants)
