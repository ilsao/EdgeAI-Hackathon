"""Swap in a large basis. Keep the previous residual books as a common control."""

import os
from pathlib import Path
from types import MethodType

import torch


def setup(obj, variant):
    idx, dim, *rate = map(int, variant.split("x"))
    p = Path(os.environ["KV_WORK"]) / "broad" / "1018500" / f"proj{idx}.pt"
    raw = torch.load(p, weights_only=True)
    obj.params["map"] = (
        (raw["axis"][..., :dim].cuda() * raw["step"][..., :dim].cuda())
        .view(36, -1, dim)
        .bfloat16()
    )
    obj.params["sigma"] = raw["sigma"][:dim].cuda()
    for k in ("rms", "mean"):
        obj.params[k] = raw[k].cuda()
    obj.dim = dim
    if rate:
        obj.ratio = rate[0]
    select = obj.select

    def budget(self, scores, ratio):
        return select(scores, 1 / (1 / ratio - (dim - 256) * 0.53125 / 147456))

    obj.select = MethodType(budget, obj)
