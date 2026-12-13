"""A two-bit correction on a larger sparse support."""

import numpy as np
import torch


def compact_pair(rec, kv, score, count):
    n = score.size(-1)
    rank = score.clone()
    rank[:, :, :4] = rank[:, :, -4:] = -1
    take = (count * 288 * 74) // 84
    idx = rank.flatten().topk(take, sorted=False).indices.sort().values
    sizes = torch.bincount(idx // (n * 8), minlength=36).tolist()
    h, p = (idx // n) % 8, idx % n
    parts = []
    start = 0
    for length, src, dest in zip(sizes, kv, rec):
        pos = slice(start, start + length)
        parts.append(
            torch.stack(
                [
                    x[0, h[pos], p[pos]].float() - y[0, h[pos], p[pos]].float()
                    for x, y in zip(src, dest)
                ],
                1,
            )
        )
        start += length
    x = torch.cat(parts).reshape(take, 2, 4, 32)
    step = x.square().mean(-1, True).sqrt().clamp_min(1e-6)
    for _ in range(4):
        q = (x / step + 1.5).round().clamp(0, 3) - 1.5
        step = ((x * q).sum(-1, True) / q.square().sum(-1, True)).clamp_min(1e-7)
    step = step.half()
    q = (x / step + 1.5).round().clamp(0, 3).byte()
    return (
        idx.int().cpu(),
        (q[..., 0::4] + 4 * q[..., 1::4] + 16 * q[..., 2::4] + 64 * q[..., 3::4]).cpu(),
        step.cpu(),
    )


def compact_add(layers, block):
    ix, data, step = block
    n = layers[0][0].size(2)
    ends = np.searchsorted(ix.numpy(), np.arange(37) * 8 * n)
    idx = ix.cuda().long()
    h, p = (idx // n) % 8, idx % n
    v = data.cuda()
    q = torch.stack([v % 4, (v // 4) % 4, (v // 16) % 4, v // 64], -1).flatten(-2)
    delta = ((q.float() - 1.5) * step.cuda()).flatten(-2)
    for i, pair in enumerate(layers):
        sl = slice(ends[i], ends[i + 1])
        for j, x in enumerate(pair[:2]):
            x[0, h[sl], p[sl]] = (x[0, h[sl], p[sl]].float() + delta[sl, j]).bfloat16()
    return layers
