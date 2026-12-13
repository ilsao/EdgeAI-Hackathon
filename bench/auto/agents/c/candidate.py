"""Correct row-wise key temperature using the covariance of synthesized queries."""

import torch

ARMS = ("direct", "shrink", "tails")


def encode(ctx, arm):
    if "coeff" not in ctx.shared:
        estimates = []
        for j, ((key, _), (k, v, _), (q, _), (p, _)) in enumerate(
            zip(ctx.kv, ctx.layers, ctx.probes, ctx.echoes, strict=True)
        ):
            q = torch.cat([q, p], 1).float()
            w = q.transpose(1, 2) @ q / q.size(1)
            x = k[0].float()
            wx = x @ w
            num = (wx * (key[0].float() - x)).sum(2)
            den = (wx * x).sum(2).clamp_min(1.0)
            a = num / (den + 0.05 * den.mean(1, True))
            estimates.append(torch.stack((a, num.square() / den)))
        ctx.shared["coeff"] = torch.stack(estimates, 1)
    a, r = ctx.shared["coeff"]
    # Four signed gains on all 288 heads cost 72 bytes per token.
    # If too large, store the smaller reliable set of head ids.
    h = min(288, (ctx.room - 1024) // ((ctx.n + 3) // 4 + 4))
    scores = r.masked_fill(ctx.mask == 2, 0.0).mean(-1)
    priority = scores.flatten().topk(h).indices.sort().values
    z = a.flatten(0, 1)[priority]
    if arm == "shrink":
        z = z * 0.5
    mag = z.abs().mean(1, True).clamp(0.002, 0.08) * (1.5 if arm == "tails" else 1.0)
    codes = (z / mag).round().clamp(-1, 1).add(1).byte()
    codes = torch.nn.functional.pad(codes, (0, -ctx.n % 4)).reshape(h, -1, 4)
    i, j, k, t = codes.unbind(-1)
    return priority.short().cpu(), mag.half().cpu(), (i + 4 * j + 16 * k + 64 * t).cpu()


def decode(layers, side, mask, g):
    idx, s, b = side
    n = mask.size(2)
    codes = (
        (b.cuda()[:, :, None] >> torch.arange(0, 8, 2, device="cuda")) & 3
    ).flatten(1)[:, :n]
    gain = torch.zeros((288, n), device="cuda")
    gain[idx.long().cuda()] = (codes.float() - 1) * s.cuda()
    gain = gain.view_as(mask).masked_fill(mask == 2, 0.0)
    return [
        ((k.float() * (1 + gain[j, :, :, None])).bfloat16(), v, m)
        for j, (k, v, m) in enumerate(layers)
    ]
