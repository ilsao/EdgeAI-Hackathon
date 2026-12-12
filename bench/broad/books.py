"""Compare product codes under a matched reconstructed base."""

import os
from pathlib import Path
from types import MethodType

import torch
import wide


def use(obj, name):
    j, nk, nv = map(int, name.split("x"))
    wide.setup(obj, "0x256")
    folder = Path(os.environ["KV_WORK"]) / "broad" / "1018546"
    parts = [torch.load(folder / f"{i}.pt", weights_only=True) for i in range(36)]

    def load(field):
        return torch.stack([p[field] for p in parts]).cuda()

    obj.groups = (128 // nk, 128 // nv)
    obj.params["keys"] = load(f"{j}k{nk}")
    obj.params["values"] = load(f"{j}v{nv}")
    obj.params["scale"] = load(f"scale{j}")
    if j:
        obj.params["rotate"] = load("rotate")
        obj.params["inverse"] = torch.linalg.inv(obj.params["basis"].float()).half()
        obj.quantize = MethodType(quantize, obj)
        obj.coordinates = MethodType(coordinates, obj)


def coordinates(self, layer, head, group, code):
    book = self.params["keys" if head < 8 else "values"][layer, head % 8]
    idx = torch.arange(book.size(0), device=code.device)
    z = book[idx[None], code.long()].transpose(1, 2).flatten(1)
    pc = (
        torch.nn.functional.pad(z.float(), (0, 128 - z.size(1)))
        * self.params["scale"][layer, head]
    )
    return pc @ self.params["rotate"][layer, head].float().T


def quantize(self, x, layer, head, group, power):
    x = x.float() - self.params["mean"][layer, head]
    raw = x @ self.params["basis"][layer, head].float()
    z = (raw @ self.params["rotate"][layer, head].float()) / self.params["scale"][
        layer, head
    ]
    book = self.params["keys" if head < 8 else "values"][layer, head % 8].float()
    bias = book.square().sum(-1)[:, None]
    parts = []
    groups, _, width = book.shape
    for block in z.split(1024):
        q = block[:, : groups * width].view(-1, width, groups).permute(2, 0, 1)
        parts.append((2 * (q @ book.transpose(1, 2)) - bias).argmax(-1).T.byte())
    code = torch.cat(parts)
    approx = self.coordinates(layer, head, group, code)
    gain = (raw.norm(dim=1) / approx.norm(dim=1).clamp_min(1.0e-6)).pow(power)
    return code, (gain * 96).round().clamp(1, 255).byte()
