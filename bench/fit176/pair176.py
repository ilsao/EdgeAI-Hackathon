"""Rank candidate positions by predicted attention error and quantize paired K/V corrections."""

import numpy as np
import torch


def pair_scores(layers, kv, groups):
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
        error.append(energy)
        mass.append(torch.maximum(a.amax(1), b.amax(1)) * norm.sqrt())
        impact.append((dist + 0.01 * norm).sqrt() * weight.sqrt())
    return torch.stack(error), torch.stack(mass), torch.stack(impact)


def pair_delta(rec, kv, score, count):
    n = score.size(-1)
    score = score.clone()
    score[:, :, :4] = score[:, :, -4:] = -1
    take = (count * 288) // 2
    idx = score.flatten().topk(take, sorted=False).indices.sort().values
    sizes = torch.bincount(idx // (n * 8), minlength=36).tolist()
    h, p = (idx // n) % 8, idx % n
    data = []
    start = 0
    for length, orig, approx in zip(sizes, kv, rec):
        part = slice(start, start + length)
        data.append(
            torch.stack(
                [
                    x[0, h[part], p[part]].float() - y[0, h[part], p[part]].float()
                    for x, y in zip(orig, approx)
                ],
                1,
            )
        )
        start += length
    x = torch.cat(data).reshape(take, 2, 4, 32)
    s = (x.abs().amax(-1, True).clamp_min(1e-5) / 7).half()
    c = ((x / s).round().clamp(-7, 7) + 7).byte()
    return idx.int().cpu(), (c[..., ::2] + 16 * c[..., 1::2]).cpu(), s.cpu()


def pair_apply(layers, block, gain):
    idx, c, s = block
    n = layers[0][0].size(2)
    cuts = np.searchsorted(idx.numpy(), np.arange(37) * (8 * n))
    idx = idx.cuda().long()
    h, p = (idx // n) % 8, idx % n
    c = c.cuda()
    q = torch.stack([c % 16, c // 16], -1).flatten(-2)
    delta = ((q.float() - 7) * s.cuda()).flatten(-2) * gain
    for i, pair in enumerate(layers):
        part = slice(cuts[i], cuts[i + 1])
        for j, y in enumerate(pair[:2]):
            y[0, h[part], p[part]] = (
                y[0, h[part], p[part]].float() + delta[part, j]
            ).bfloat16()
    return layers
