"""Concentrate Value corrections on rows re-read across synthetic query families."""

import torch

ARMS = ("consensus", "coverage", "redistribute")


def encode(ctx, arm):
    if "ranking" not in ctx.shared:
        scores = []
        for (key, val), (k, v, _), left, right in zip(
            ctx.kv, ctx.layers, ctx.probes, ctx.echoes, strict=True
        ):
            signals = []
            for q, z in (left, right):
                w = (q @ key[0].transpose(1, 2)).float() / 128**0.5
                w = (w - torch.logaddexp(w.logsumexp(-1), z)[:, :, None]).exp()
                signals.append((w.square().mean(1) + 1e-12).sqrt())
            err = (val[0].float() - v[0].float()).abs().mean(-1)
            err = err / ctx.g["scale_head"](v[0]).squeeze(-1)
            a, b = signals
            scores.append(
                torch.stack(
                    ((a * b).sqrt() * err, (a + b) * err, torch.maximum(a, b) * err)
                )
            )
        ctx.shared["ranking"] = torch.stack(scores, 1)
    score = ctx.shared["ranking"][ARMS.index(arm)]
    if arm == "coverage":
        score = score / (score.mean(-1, True) + 1e-6).sqrt()
    at = (
        score.masked_fill(ctx.mask == 2, -1.0)
        .flatten()
        .topk(ctx.room // 38)
        .indices.sort()
        .values
    )
    counts = torch.bincount(at // (8 * ctx.n), minlength=36).tolist()
    y = []
    for raw, new, ix in zip(ctx.kv, ctx.layers, at.split(counts), strict=True):
        h, t = ix // ctx.n % 8, ix % ctx.n
        y.append(raw[1][0, h, t].float() - new[1][0, h, t].float())
    d = torch.cat(y)
    s = (d.abs().mean(-1, True) * 0.6).clamp_min(1e-6)
    for _ in range(3):
        code = (d / (2 * s) + 2).floor().clamp(0, 3)
        v = code * 2 - 3
        s = ((v * d).sum(-1, True) / v.square().sum(-1, True)).clamp_min(1e-6)
    a, b, c, d = code.byte().reshape(len(code), 32, 4).unbind(-1)
    return at.int().cpu(), s.half().cpu(), (a + 4 * b + 16 * c + 64 * d).cpu()


def decode(layers, side, mask, g):
    idx, s, b = side
    n = mask.size(2)
    counts = torch.bincount(idx.long() // (8 * n), minlength=36).tolist()
    codes = (
        (b.cuda().unsqueeze(-1) >> torch.arange(0, 8, 2, device="cuda")) & 3
    ).flatten(1)
    d = (codes.float() * 2 - 3) * s.cuda()
    out = []
    for (k, v, m), i, res in zip(
        layers, idx.cuda().long().split(counts), d.split(counts), strict=True
    ):
        h, t = i // n % 8, i % n
        y = v.clone()
        y[0, h, t] = (v[0, h, t].float() + res).bfloat16()
        out.append((k, y, m))
    return out
