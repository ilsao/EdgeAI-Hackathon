"""Calibrate position selection with local, cross-head and content features."""

import os
from pathlib import Path
from types import MethodType

import torch
import torch.nn.functional as F
from pair import rotary


def features(obj, kv, scores):
    n = scores.size(-1)
    pos = torch.arange(n, device="cuda")
    log = scores.clamp_min(1e-10).log()
    global_log = log.mean((0, 1))
    support = (log > log.mean(-1, keepdim=True)).float().mean((0, 1))

    def smooth(x):
        return F.avg_pool1d(x, 5, 1, 2, count_include_pad=False)

    common = [global_log, smooth(global_log[None, None])[0, 0], support, pos / n]
    chunks = []
    for i, (k, v) in enumerate(kv):
        x = (
            torch.cat((rotary(k[0], pos, True), v[0].float()), 0)
            - obj.params["mean"][i, :, None].float()
        )
        pc = x @ obj.params["basis"][i].float()
        kn, vn = pc.norm(dim=-1).clamp_min(1e-8).log().chunk(2, 0)
        a = log[i]
        stats = torch.stack(
            [
                a,
                smooth(a[None])[0],
                F.max_pool1d(a[None], 5, 1, 2)[0],
                kn,
                vn,
                *[c.expand_as(a) for c in common],
            ],
            -1,
        )
        m = torch.cat((stats, pc[:8, :, :16], pc[8:, :, :16]), -1)
        std, mean = torch.std_mean(m[:, 4:-4], 1, keepdim=True)
        z = ((m - mean) / std.clamp_min(1e-7)).clamp(-3, 3)
        z[:, :, :9] *= 2
        chunks.append(z.half())
    return torch.stack(chunks)


def gate(feat, w):
    return (
        torch.bmm(feat.flatten(0, 1).float(), w.reshape(288, -1, 1)).reshape(
            *feat.shape[:3]
        )
        * 0.15
    )


def attach(obj, mode):
    path = Path(os.environ["KV_WORK"]) / "latent" / os.environ["GATE_JOB"]
    weights = (
        torch.stack(
            [torch.load(path / f"{i}.pt", weights_only=True)[-1] for i in range(16)]
        )
        .mean(0)
        .cuda()
    )
    strength = float(mode)
    obj.params = dict(obj.params)
    obj.params["factor"] = (0.2 * weights[:, :, :2].permute(2, 0, 1).tanh()).exp()
    obj.params["delta"] = obj.params["delta"] + strength * weights[:, :, 2]
    original = obj.importance

    def importance(self, kv, qs, info):
        scores = original(kv, qs, info)
        adjust = gate(features(self, kv, scores), weights[:, :, 3:]) * strength
        new = scores * adjust.clamp(-4, 4).exp()
        # Counteract the additional per-head normalization in select().
        ratio = new[:, :, 4:-4].mean(-1, True) / scores[:, :, 4:-4].mean(
            -1, True
        ).clamp_min(1e-10)
        return new * ratio.pow(1.5)

    obj.importance = MethodType(importance, obj)
