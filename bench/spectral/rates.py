"""Joint rate allocation for shared and sparse codes."""

import os
from pathlib import Path
from types import MethodType

import torch


def configure(obj, name):
    dim, width, *value = map(int, name.split("x"))
    v = value[0] if value else 8
    job = "1018187" if value else "1018041"
    root = Path(os.environ["KV_WORK"])
    if dim == 256:
        path = root / "latent" / "1017822"

        def load(key):
            return torch.load(path / f"{key}.pt", weights_only=True).cuda()
    else:
        parts = [
            torch.load(root / "spectral" / job / f"{dim}-{i}.pt", weights_only=True)
            for i in range(36)
        ]

        def load(key):
            return torch.stack([part[key] for part in parts]).cuda()

    proj = torch.load(root / "latent" / "1017800" / "projection.pt", weights_only=True)
    obj.params["map"] = (
        (proj["axis"][..., :dim].cuda() * proj["step"][..., :dim].cuda())
        .view(36, -1, dim)
        .bfloat16()
    )
    obj.params["sigma"] = proj["sigma"][:dim].cuda()
    obj.dim = dim
    obj.groups = (128 // width, 128 // v)
    if value:
        obj.ratio = 172.0
    obj.params["keys"] = load(f"k{width}")
    obj.params["values"] = load(f"v{v}")
    obj.params["scale"] = load("scale")
    select = obj.select

    def budget(self, scores, ratio):
        return select(scores, 1 / (1 / ratio - (dim - 256) * (0.5 + 2 / 64) / 147456))

    obj.select = MethodType(budget, obj)


def compact(obj, name):
    k, v = map(int, name.split("x"))
    root = Path(os.environ["KV_WORK"]) / "spectral" / "1018059"
    parts = [torch.load(root / f"256-{i}.pt", weights_only=True) for i in range(36)]
    obj.groups = (128 // k, 128 // v)
    for key, src in [("keys", f"k{k}"), ("values", f"v{v}"), ("scale", "scale")]:
        obj.params[key] = torch.stack([p[src] for p in parts]).cuda()
    obj.ratio = 172 if k + v < 13 else 171.5
