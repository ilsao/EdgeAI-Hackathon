"""Predict a bounded reconstruction adjustment from local activation statistics."""

import torch
from blend import rotary


def statistics(parts, scale):
    x, proj, err, sel, level = parts

    def length(t):
        return (t.float().square().mean(-1) + 1.0e-10).log()

    local = proj.roll(1, 1)
    values = [
        length(x),
        length(proj),
        length(err),
        length(x - proj),
        length(proj - local),
        length(proj - proj.roll(-1, 1)),
        (x.float() * proj.float()).mean(-1),
        proj.float().abs().amax(-1),
        x.float().abs().amax(-1),
        level.mean(0, True).expand_as(level),
        sel.float().mean(0, True).expand_as(level),
        scale.expand_as(level),
    ]
    feat = torch.stack(values, -1)
    # A head-specific model sees only reconstructed features, no IDs or labels.
    std, mean = torch.std_mean(feat[:, 4:-4], 1, keepdim=True)
    a = ((feat - mean) / std.clamp_min(1.0e-6)).clamp(-2.5, 2.5)
    a = torch.cat((torch.ones_like(a[:, :, :1]), a * 0.5), 2)
    return a.bfloat16()


def expanded(parts):
    values = list(parts)
    scale = torch.stack([s[3][:8].float().mean(0) for s in values]).mean(0)[None]
    for item in values:
        yield (*item, statistics(item, scale))


def candidate(parts, layers, params, prior):
    out = []
    n = layers[0][0].size(2)
    pos = torch.arange(n, device="cuda")
    for i, (x, proj, err, sel, level, feat) in enumerate(parts):
        # Learn a bounded deviation from the synthetic-only blended reconstruction.
        m = feat.float() @ params[i].reshape(16, feat.size(-1), -1)
        a, b = m.chunk(2, -1)
        low, high = prior[i].unbind(1)
        c = torch.where(sel[:, :, None], high[:, None], low[:, None])
        base = c[:, :, :5] + level[:, :, None] * c[:, :, 5:] * 0.4
        adapted = 0.09 * torch.where(sel[:, :, None], b, a).tanh()
        coeff = (base + adapted).bfloat16()
        y = x + (
            x * coeff[:, :, 0, None]
            + proj * coeff[:, :, 1, None]
            + err * coeff[:, :, 2, None]
            + proj.roll(1, 1) * coeff[:, :, 3, None]
            + proj.roll(-1, 1) * coeff[:, :, 4, None]
        )
        k, v, m = layers[i]
        pair = []
        for a, b in ((k, rotary(y[:8], pos).bfloat16()), (v, y[8:])):
            pair.append(torch.cat((a[:, :, :4], b[None, :, 4:-4], a[:, :, -4:]), 2))
        out.append((*pair, m))
    return out


def decode_features(parts, mask):
    scale = mask.float().mean((0, 1))[None]
    for item in parts:
        yield (*item, statistics(item, scale))
