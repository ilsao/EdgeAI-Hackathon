"""Fit low-dimensional per-head temperature and value calibration on probe continuations."""

import sys
import zlib

import numpy as np
import torch
from panel176 import size
from pilot185 import trial
from probes import queries


def groups(inner):
    (fields, _), detail = inner[0]
    bits = np.frombuffer(zlib.decompress(fields[3].numpy()), dtype=np.uint8)
    mask = torch.from_numpy(np.unpackbits(bits)).cuda().reshape(36, 8, -1)
    mask.view(-1)[detail[0].cuda().long()] = 2
    mask[:, :, :4] = 2
    mask[:, :, -4:] = 2
    return mask


def response(kv, rec, qs, mask):
    normal = []
    for i, ((orig, raw), (k, v, _), (q, z)) in enumerate(zip(kv, rec, qs)):

        def see(x, vals, q=q, z=z):
            logits = (q @ x[0].transpose(1, 2)).float() / 128**0.5
            den = logits.logsumexp(-1)
            mass = (den - z).sigmoid()
            p = (logits - den[:, :, None]).exp()
            mean = (p.bfloat16() @ vals[0]).float()
            return den, mass, mean, p, logits

        ref, h, target, _, _ = see(orig, raw)
        den, m, mean, prob, logits = see(k, v)
        weight = (h * m).sqrt()[:, :, None]
        norm = (
            v[0, :, 4:-4]
            .float()
            .square()
            .mean((1, 2))
            .sqrt()
            .clamp_min(1e-6)[:, None, None]
        )
        # The last coordinate tracks how much attention escapes to the query itself.
        tail = (ref - den).clamp(-2, 2)[:, :, None] * (1 - m[:, :, None])
        y = torch.cat([(target - mean) / norm, tail * 5], -1)
        cols = []
        for j in [0, 1]:
            p = prob * (mask[i] == j)[:, None]
            a = (p.bfloat16() @ v[0]).float() / norm
            dp = p * logits
            rate = dp.sum(-1, True)
            b = ((dp.bfloat16() @ v[0]).float() - rate * mean) / norm
            cols += [
                torch.cat([a, torch.zeros_like(tail)], -1),
                torch.cat([b, rate * (1 - m[:, :, None]) * 5], -1),
            ]
        mat = (torch.stack([*cols, y], dim=1) * weight[:, None]).flatten(2)
        normal.append(mat @ mat.transpose(-1, -2))
    return torch.stack(normal)


def solve_calib(normal, ridge):
    base = normal[:, :, :4, :4]
    d = base.diagonal(dim1=-2, dim2=-1).clamp_min(1.0)
    reg = torch.diag_embed(ridge * (d + d.mean(2, True) * 0.08))
    sol = torch.linalg.solve_ex(base + reg, normal[:, :, :4, 4:])[0].squeeze(-1)
    return sol.nan_to_num().clamp(-0.16, 0.16).half()


def apply_calib(rec, mask, sol):
    out = []
    for i, (k, v, m) in enumerate(rec):
        s0, t0, s1, t1 = sol[i].float().unbind(-1)
        sel = mask[i]

        def gain(a, b, sel=sel):
            return (
                1
                + torch.where(
                    sel == 0, a[:, None], torch.where(sel == 1, b[:, None], 0.0)
                )[:, :, None]
            )

        out.append(
            (
                (k.float() * gain(t0, t1)).bfloat16(),
                (v.float() * gain(s0, s1)).bfloat16(),
                m,
            )
        )
    return out


def variants(obj, kit, kv, q, ids, rec, row):
    m = groups(obj.inner_packet(row["packet"]))
    system = response(kv, rec, queries(obj, kv, ids), m)
    for name, penalty, a, b in [
        ("reg", 1.0, 0.5, 0.5),
        ("full", 0.3, 1.0, 1.0),
        ("weak", 0.3, 0.25, 0.25),
        ("key", 0.3, 0.0, 0.6),
        ("val", 0.3, 0.6, 0.0),
        ("rev", 0.3, -0.4, -0.4),
    ]:
        w = solve_calib(system, penalty)
        w[..., 0::2] *= a
        w[..., 1::2] *= b
        yield (
            name,
            apply_calib(rec, m, w),
            size((row["packet"], w.cpu())),
            {"magnitude": float(w.abs().mean())},
        )


if __name__ == "__main__":
    trial(sys.argv[1], sys.argv[2], int(sys.argv[3]), "delay", variants)
