"""Estimate omitted, repeated-token residuals by averaging same-symbol corrections."""

import torch

ARMS = ("retrieval", "robust", "rare")


def encode(ctx, arm):
    ids = ctx.ids.flatten().long()
    _, cluster, pop = ids.unique(return_inverse=True, return_counts=True)
    order = pop.argsort(descending=True, stable=True)
    keep = order[pop[order] >= 2]
    label = order.argsort()[cluster]
    limit = min(len(keep), 512)
    # Transmit cluster assignment, never a vocabulary or token id.
    tag = torch.where(label < limit, label, limit)
    n = ctx.n
    valid = ctx.mask != 2
    direction = []
    confidence = []
    for j, ((_, raw), (_, v, _)) in enumerate(zip(ctx.kv, ctx.layers, strict=True)):
        z = (raw[0].float() - v[0].float()) * valid[j, :, :, None]
        if arm == "robust":
            length = z.norm(dim=-1, keepdim=True)
            z = z * (1.5 * length.mean(1, True) / length.clamp_min(1.0e-6)).clamp_max(
                1.0
            )
        count = z.new_zeros(8, limit + 1).index_add_(1, tag, valid[j].float())[
            :, :limit
        ]
        delta = z.new_zeros(8, limit + 1, 128).index_add_(1, tag, z)[:, :limit]
        delta = delta / (count + (1.5 if arm == "rare" else 3.0))[:, :, None]
        priority = (
            delta.square().mean(-1)
            * count
            / ctx.g["scale_head"](v[0]).flatten()[:, None].square()
        )
        if arm == "retrieval":
            q, f = ctx.probes[j]
            k = ctx.kv[j][0][0]
            z = (q @ k.transpose(1, 2)).float() / 128**0.5
            attn = (z - torch.logaddexp(z.logsumexp(-1), f)[:, :, None]).exp()
            weight = attn.mean(1)
            read = z.new_zeros(8, limit + 1).index_add_(1, tag, weight)[:, :limit]
            priority = priority * (read / count.clamp_min(1) + 0.05 / n).sqrt()
        elif arm == "rare":
            priority = priority / count.clamp_min(1).sqrt()
        direction.append(delta)
        confidence.append(priority.masked_fill(count < 2, 0.0))
    y = torch.cat(direction).flatten(0, 1)
    rank = torch.cat(confidence).flatten()
    idx = rank.topk(min(len(y), max(0, (ctx.room - 2 * n) // 70))).indices.sort().values
    q, s = ctx.g["quantize"](y[idx])
    return tag.short().cpu(), limit, idx.int().cpu(), q, s


def decode(layers, side, mask, g):
    tag, limit, idx, q, s = side
    if not limit:
        return layers
    z = q.cuda()
    d = (torch.stack([z % 16, z // 16], -1).flatten(-2).float() - 7) * s.cuda()
    table = torch.zeros(288 * limit, 128, device=z.device)
    table[idx.long().cuda()] = d
    lookup = torch.nn.functional.pad(table.view(36, 8, limit, 128), (0, 0, 0, 1))
    index = tag.long().cuda()
    return [
        (
            k,
            (v.float() + lookup[j, :, index] * (mask[j] != 2)[:, :, None]).bfloat16(),
            m,
        )
        for j, (k, v, m) in enumerate(layers)
    ]
