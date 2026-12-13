"""Headwise low-rank projected key residuals. Development data only."""

import sys

import numpy as np
import torch
from correct import distortion, priority, single_add, single_stream
from fd import inner, run, size


def projections(rec, kv, probe):
    # Stabilize the query subspace with a small ridge in logit space.
    cov = []
    for (q, z), (k, v) in zip(probe, kv):
        a = (q @ k[0].transpose(1, 2)).float() / 128**0.5
        weight = (
            (a[:, :, 4:-4].logsumexp(-1) - torch.logaddexp(a.logsumexp(-1), z))
            .exp()
            .sqrt()
        )
        u = q.float() / 128**0.5
        cov.append(
            u.transpose(1, 2)
            @ (u * weight[:, :, None])
            / weight.sum(1)[:, None, None].clamp_min(0.01)
        )
    cov = torch.cat(cov)
    # Four dominant modes. Modified Gram-Schmidt avoids synchronized QR.
    c = cov.clone()
    cols = []
    h = torch.arange(len(c), device=c.device)
    for _ in range(4):
        u = c[h, c.diagonal(dim1=1, dim2=2).argmax(1), :, None]
        for __ in range(3):
            u = c @ torch.nn.functional.normalize(u, dim=1)
        u = torch.nn.functional.normalize(u, dim=1)
        cols.append(u.squeeze(-1))
        c = c - u @ (u.transpose(1, 2) @ c)
        c = c - (c @ u) @ u.transpose(1, 2)
    bases = torch.stack(cols, 1)
    s = bases.abs().amax(-1, True).clamp_min(1.0e-5).half() / 7
    ix = (bases / s).round().clamp(-7, 7).byte() + 7
    packed = ix[:, :, ::2] + ix[:, :, 1::2] * 16
    basis = (ix.float() - 7) * s
    c = cov @ basis.transpose(1, 2)
    proj = c @ torch.linalg.inv_ex(basis @ c + torch.eye(4, device=c.device) * 0.04)[0]
    coef = []
    for (k, v, _), (key, val), mat in zip(rec, kv, proj.split(8)):
        coef.append((key[0].float() - k[0].float()) @ mat)
    return (packed.cpu(), s.cpu()), torch.stack(coef)


def encode_keys(pair, coef, score, count):
    take = max(0, (count - 4 * 66 * 288 - 1280) // 6)
    score[..., :4] = score[..., -4:] = -1
    idx = score.flatten().topk(take, sorted=False).indices.sort().values
    x = coef.reshape(-1, 4)[idx].clamp(-25, 25)
    # sign + 3 bits companded magnitude
    x = (2.55 * x.abs().sqrt()).round().clamp(0, 7) * x.sign()
    x = (x + 7).byte()
    code = x[:, 0::2] + x[:, 1::2] * 16
    return pair, idx.int().cpu(), code.cpu()


def add_keys(layers, block, alpha=1.0):
    (p, s), ix, code = block
    n = layers[0][0].size(2)
    ends = np.searchsorted(ix.numpy(), np.arange(37) * 8 * n)
    idx = ix.cuda().long()
    h, t = (idx // n) % 8, idx % n

    def expand(x):
        x = x.cuda()
        return torch.stack([x % 16, x // 16], -1).flatten(-2).float() - 7

    basis = expand(p) * s.cuda()
    val = expand(code)
    val = val.sign() * (val / 2.55).square() * alpha
    delta = (val.unsqueeze(-1) * basis[idx // n]).sum(1)
    for i, (k, v, m) in enumerate(layers):
        sl = slice(ends[i], ends[i + 1])
        k[0, h[sl], t[sl]] = (k[0, h[sl], t[sl]].float() + delta[sl]).bfloat16()
    return layers


def duplicate(rec):
    return [(k.clone(), v.clone(), m) for k, v, m in rec]


def variants(old, obj, kv, q, ids, row):
    _, wire, rec = inner(old, obj, kv, q, ids, row)
    g = obj.finalize.__globals__
    probe = g["future_queries"](obj, kv, ids)
    n = ids.numel()
    free = int(n * 147456 / 185.25) - size(wire) - 4608
    errors = distortion(rec, kv, probe)
    pair, c = projections(rec, kv, probe)
    rank = priority(errors, 0.5, 1.0, 0)
    for name, key, vl, ratio, alpha in [
        ("sub", 1, 0, 0, 1.0),
        ("damp", 1, 0, 0, 0.55),
        ("mix", 1, 0, 0.36, 1.0),
        ("raw", 0, 1, 1, 1.0),
        ("plain", 0, 2, 1, 1.0),
    ]:
        extra = None
        keypack = None
        out = duplicate(rec)
        if key and free > 82000:
            if ratio:
                take = int((free - 80000) * ratio)
            else:
                take = 0
            keypack = encode_keys(pair, c, rank[:, 0].clone(), free - take)
            out = add_keys(out, keypack, alpha)
        else:
            take = free
        count = take // (288 * 74)
        if count > 0:
            order = priority(errors, 0.5, vl, 0)
            extra = single_stream(rec, kv, order, count)
            out = single_add(out, extra)
        b = size((wire, keypack, extra))
        yield (
            name,
            out,
            b,
            {
                "k": 0 if keypack is None else len(keypack[1]),
                "raw": 0 if extra is None else len(extra[0]),
            },
        )
        del out


if __name__ == "__main__":
    run(sys.argv[1], int(sys.argv[2]), variants)
