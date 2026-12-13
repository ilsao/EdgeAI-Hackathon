"""Compress the residual error along a per-head query direction. No future questions."""

import sys

import torch
from ans185 import wire185
from panel176 import size
from pilot185 import trial
from probe185 import groups
from probes import queries
from smoke185 import setup


def direction(kv, rec, qs):
    vectors = []
    for (k, _), (x, _, _), (q, z) in zip(kv, rec, qs):
        t = (q @ k[0].transpose(1, 2)).float() / 128**0.5
        a = (q @ x[0].transpose(1, 2)).float() / 128**0.5

        def body(logits, z=z):
            return (
                logits[:, :, 4:-4].logsumexp(2)
                - torch.logaddexp(z, logits.logsumexp(2))
            ).exp()

        prob = (body(t) * body(a)).sqrt().clamp_min(1e-3)
        vec = (q.float() * prob[:, :, None]).sum(1)
        # Power iterations on the second moment of queries that use the article.
        mat = q.float().transpose(1, 2) @ (q.float() * prob[:, :, None])
        for _ in range(6):
            vec = torch.nn.functional.normalize(
                (mat @ vec[:, :, None]).squeeze(-1), dim=1
            )
        vectors.append(vec)
    return torch.stack(vectors).half()


def codes(kv, rec, vec, mask):
    x = torch.stack(
        [
            ((a[0].float() - b[0].float()) * v[:, None]).sum(-1)
            for (a, _), (b, _, _), v in zip(kv, rec, vec)
        ]
    )
    scale = (x.square() * mask).sum(2) / mask.sum(2).clamp_min(1)
    scale = scale.sqrt().clamp_min(1e-4).half()
    norm = x / scale.float()[:, :, None]
    return norm, scale


def patch(mask, norm, scale, vec, bits):
    if bits == 2:
        code = (norm[mask] / 1.1 + 1.5).round().clamp(0, 3).byte()
        q = torch.nn.functional.pad(code, (0, (-len(code)) % 4)).view(-1, 4)
        packed = q[:, 0] + 4 * q[:, 1] + 16 * q[:, 2] + 64 * q[:, 3]
    else:
        code = (norm[mask] / 0.37 + 7.5).round().clamp(0, 15).byte()
        q = torch.nn.functional.pad(code, (0, (-len(code)) % 2)).view(-1, 2)
        packed = q[:, 0] + 16 * q[:, 1]
    return packed.cpu(), scale.cpu(), vec.cpu(), bits


def correct(layers, mask, block, strength):
    data, scale, vec, bits = block
    data = data.cuda()
    if bits == 2:
        q = torch.stack(
            [data % 4, (data // 4) % 4, (data // 16) % 4, data // 64], 1
        ).flatten()
        val = (q.float() - 1.5) * 1.1
    else:
        q = torch.stack([data % 16, data // 16], 1).flatten()
        val = (q.float() - 7.5) * 0.37
    x = torch.zeros(mask.shape, device="cuda")
    x.masked_scatter_(mask, val)
    y = scale.cuda().float() * strength
    result = []
    for (k, v, m), a, d, w in zip(layers, y, vec.cuda(), x):
        delta = (a[:, None] * w)[:, :, None] * d[:, None]
        result.append(((k.float() + delta).bfloat16(), v, m))
    return result


def variants(obj, kit, kv, q, ids, rec, row):
    inner = obj.inner_packet(row["packet"])
    wire = wire185(obj, inner)
    mask = groups(inner) == 1
    vec = direction(kv, rec, queries(obj, kv, ids))
    norm, s = codes(kv, rec, vec, mask)
    for bits in (2, 4):
        block = patch(mask, norm, s, vec, bits)
        for power in (0.3, 0.65, 1.0):
            cand = correct(rec, mask, block, power)
            yield f"k{bits}-{power}", cand, size((wire, block)), {}


if __name__ == "__main__":
    trial(sys.argv[1], sys.argv[2], int(sys.argv[3]), "delay", variants, setup)
