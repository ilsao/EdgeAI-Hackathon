"""Predict unobserved residuals from the encoded rows using remaining principal directions."""

import os
import zlib
from pathlib import Path
from types import MethodType

import numpy as np
import torch
from precision import rotary


def infer(obj, layers, packet, strength):
    blob, side = packet
    n = side[0].size(0)
    positions = torch.arange(n, device="cuda")
    keep = (
        torch.from_numpy(
            np.unpackbits(
                np.frombuffer(zlib.decompress(blob[3].numpy()), dtype=np.uint8)
            )
        )
        .view(36, 8, n)
        .cuda()
        .bool()
    )
    sparse = obj.restore(
        (
            *blob[:-1],
            (88 * torch.exp2((blob[-1] // 16).float() * 0.1)).round().byte(),
            (88 * torch.exp2((blob[-1] % 16).float() * 0.1)).round().byte(),
        )
    )
    proj = obj.params["extra"]
    rank = proj.size(2)
    z = torch.zeros(n, rank, device="cuda")
    conf = torch.zeros_like(z)
    for i, (k, v, m) in enumerate(sparse):
        count = m[0].sum(-1)
        mask = (positions[None, : k.size(2)] >= 4) & (
            positions[None, : k.size(2)] < count[:, None] - 4
        )
        pos = keep[i].nonzero()[:, 1]
        x = torch.zeros(16, n, 128, device="cuda")
        x[:8][keep[i]] = rotary(k[0, mask], pos, True)
        x[8:][keep[i]] = v[0, mask].float()
        x -= obj.params["mean"][i, :, None]
        x = (x @ obj.params["basis"][i].float()) / obj.params["rms"][i, :, None]
        x *= keep[i].repeat(2, 1)[:, :, None]
        a = proj[i]
        z += (x.transpose(0, 1).reshape(n, -1).bfloat16() @ a).float()
        energy = a.float().square().view(2, 8, 128, rank).sum((0, 2))
        conf += keep[i].T.float() @ energy
    est = (z / (conf + 0.10) * strength).bfloat16()
    keep[:, :, :4] = keep[:, :, -4:] = True
    for i, (k, v, _) in enumerate(layers):
        y = (est @ proj[i].T).view(n, 16, 128).transpose(0, 1)
        delta = (y.float() * obj.params["rms"][i, :, None]) @ obj.params["inverse"][
            i
        ].float()
        use = ~keep[i, :, :, None]
        k[0].add_(rotary(delta[:8], positions) * use * 0.7)
        v[0].add_(delta[8:] * use * 0.85)
    return layers


def attach(obj, strength):
    raw = torch.load(
        Path(os.environ["KV_WORK"]) / "latent" / "1017800" / "projection.pt",
        weights_only=True,
    )
    obj.params = dict(obj.params)
    obj.params["extra"] = (
        (raw["axis"][..., 256:].cuda() * raw["step"][..., 256:].cuda())
        .view(36, -1, 256)
        .bfloat16()
    )
    decode = obj.decompress

    def decompress(self, packet):
        return infer(self, decode(packet), packet, float(strength))

    obj.decompress = MethodType(decompress, obj)


def packed_axis(raw):
    z = (raw["axis"][..., 256:].float() * (7 / 127)).round().clamp(-7, 7).byte() + 7
    packed = z[..., ::2] + 16 * z[..., 1::2]
    step = (raw["step"][..., 256:].float() * (127 / 7)).half()
    return packed, step


def unpacked_axis(packed, step):
    z = torch.stack([packed % 16, packed // 16], -1).flatten(-2)
    return ((z.float() - 7) * step).view(36, -1, 256).bfloat16()


def narrow(obj, strength):
    attach(obj, strength)
    raw = torch.load(
        Path(os.environ["KV_WORK"]) / "latent" / "1017800" / "projection.pt",
        weights_only=True,
    )
    packed, step = packed_axis(raw)
    obj.params["extra"] = unpacked_axis(packed.cuda(), step.cuda())
