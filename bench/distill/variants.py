"""Synthetic-only tests of alternative rate control and attention error correction."""

import os
from pathlib import Path
from types import MethodType

import torch


def select(self, scores, ids):
    x = scores.clone()
    n = len(ids)
    mean = x[:, :, 4:-4].mean(-1, keepdim=True).clamp_min(1e-8)
    x *= self.params["sensitivity"][:, :, None].pow(self.priority) / mean.pow(
        self.relative
    )
    if hasattr(self, "delta"):
        x *= self.delta[:, :, None].exp()
    if self.digits != 1:
        tokens = [
            self.tok.encode(str(i), add_special_tokens=False)[0] for i in range(10)
        ]
        num = torch.isin(ids, ids.new_tensor(tokens)).float()
        zone = torch.nn.functional.max_pool1d(num[None, None], 5, 1, 2)
        x *= 1 + (self.digits - 1) * (0.6 * num + 0.4 * zone)
    x[:, :, :4] = -1
    x[:, :, -4:] = -1
    if self.tail:
        x[:, :, -4 - self.tail : -4] = torch.inf
    if self.floor:
        x.scatter_(-1, x.topk(int(n * self.floor), sorted=False).indices, torch.inf)
    budget = max(1, int((n * 512 / self.ratio - 2080 - n / 8) * 288 / self.cost))
    mask = torch.zeros_like(x.flatten(), dtype=torch.bool)
    mask[x.flatten().topk(budget, sorted=False).indices] = True
    return mask.view_as(x)


def configure(obj, name):
    obj.relative = obj.priority
    obj.cost = 26
    obj.tail = obj.floor = 0
    obj.select = MethodType(select, obj)
    for part in name.split("-"):
        if part == "small":
            obj.cost = 25
        elif part.startswith("m") and "_" in part:
            continue
        elif part.startswith("end"):
            obj.tail = int(part[3:])
        elif part.startswith("min"):
            obj.floor = float(part[3:])
        elif part.startswith("num"):
            obj.digits = float(part[3:])
        elif part.startswith("head"):
            obj.priority = float(part[4:])
        elif part.startswith("mean"):
            obj.relative = float(part[4:])
        elif part.startswith("learn"):
            epoch, strength = part[5:].split("_")
            folder = (
                Path(os.environ["KV_WORK"])
                / "distill"
                / os.getenv("LEARN_JOB", "1017277")
            )
            trained = torch.stack(
                [torch.load(folder / f"{i}.pt", weights_only=True) for i in range(16)]
            )
            obj.delta = trained[:, int(epoch) - 1].mean(0).cuda() * float(strength)
        elif part.startswith("joint"):
            epoch, strength = part[5:].split("_")
            folder = (
                Path(os.environ["KV_WORK"])
                / "distill"
                / os.getenv("JOINT_JOB", "1017351")
            )
            trained = torch.stack(
                [torch.load(folder / f"{i}.pt", weights_only=True) for i in range(16)]
            )
            means = trained[:, int(epoch) - 1].mean(0).cuda()
            obj.delta = means[0]
            obj.factor = (float(strength) * 0.20 * means[1:].tanh()).exp()
        elif part.startswith("gain"):
            obj.gain = tuple(map(float, part[4:].split("_")))
        elif part.startswith("size"):
            obj.ratio = float(part[4:])
        else:
            raise ValueError(part)
    return obj
