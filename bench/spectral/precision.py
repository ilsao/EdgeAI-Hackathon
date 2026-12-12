"""Use measured prediction error and replay importance jointly to allocate residuals."""

import os
from pathlib import Path
from types import MethodType

import torch


def rotary(x, positions, inverse=False):
    freq = positions.float()[:, None] * 1000000 ** (
        -torch.arange(0, 128, 2, device=x.device) / 128
    )
    co, si = freq.cos(), freq.sin()
    if inverse:
        si = -si
    a, b = x.float().chunk(2, -1)
    return torch.cat((a * co - b * si, b * co + a * si), -1)


def evidence(obj, residual, scores):
    pos = torch.arange(scores.size(-1), device="cuda")
    log = scores.clamp_min(1e-11).log()
    global_score = log.mean((0, 1))
    features = []
    for i, (k, v) in enumerate(residual):
        x = (
            torch.cat((rotary(k[0], pos, True), v[0].float()))
            - obj.params["mean"][i, :, None].float()
        )
        pc = x @ obj.params["basis"][i].float()
        ell = pc.norm(dim=-1).clamp_min(1e-7).log()
        shape = (pc.norm(dim=-1) / x.norm(dim=-1).clamp_min(1e-8)).clamp_min(1e-7).log()
        head = log[i]
        local = torch.nn.functional.avg_pool1d(
            head[None], 5, 1, 2, count_include_pad=False
        )[0]
        m = torch.stack(
            [
                head,
                local,
                global_score.expand_as(head),
                *ell.chunk(2, 0),
                *shape.chunk(2, 0),
            ],
            -1,
        )
        m = torch.cat((m, pc[:8, :, :8], pc[8:, :, :8]), -1)
        std, mean = torch.std_mean(m[:, 4:-4], 1, keepdim=True)
        z = ((m - mean) / std.clamp_min(1e-7)).clamp(-3, 3)
        z[:, :, :7] *= 2
        features.append(z.half())
    return torch.stack(features)


def shift(features, weights):
    n = features.size(2)
    adj = (
        torch.bmm(
            features.flatten(0, 1).float(), weights[:, :, 5:].reshape(288, -1, 1)
        ).view(36, 8, n)
        * 0.20
    )
    return adj + weights[:, :, 4, None]


def configure(obj, amount):
    loc = Path(os.environ["KV_WORK"]) / "spectral" / os.environ["LEARN_JOB"]
    w = (
        torch.stack(
            [torch.load(loc / f"{i}.pt", weights_only=True)[-1] for i in range(16)]
        )
        .mean(0)
        .cuda()
    )
    obj.params["precision"] = w * float(amount)
    obj.params["adjust"] = obj.params["adjust"] * (
        0.18 * w[:, :, :4].tanh()
    ).exp().view(36, 8, 2, 2).permute(0, 2, 3, 1)
    base = obj.pack

    def pack(self, residual, scores, ratio):
        feat = evidence(self, residual, scores)
        adj = shift(feat, self.params["precision"]).clamp(-4, 4)
        new = scores * adj.exp()
        rel = new[:, :, 4:-4].mean(-1, True) / scores[:, :, 4:-4].mean(
            -1, True
        ).clamp_min(1e-10)
        return base(residual, new * rel.pow(1.5), ratio)

    obj.pack = MethodType(pack, obj)
