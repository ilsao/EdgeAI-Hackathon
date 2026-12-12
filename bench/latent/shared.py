"""Code a low-rate approximation shared across heads for the missing positions."""

import os
import zlib
from pathlib import Path
from types import MethodType

import numpy as np
import torch
from pair import rotary


def encode(obj, kv):
    n = kv[0][0].size(2)
    pos = torch.arange(n, device="cuda")
    reduced = torch.zeros(n, obj.dim, device="cuda")
    for i, (k, v) in enumerate(kv):
        x = (
            torch.cat((rotary(k[0], pos, True), v[0].float()))
            - obj.params["mean"][i, :, None]
        )
        y = (x @ obj.params["basis"][i].float()) / obj.params["rms"][i, :, None]
        z = y.transpose(0, 1).reshape(n, -1)
        reduced += (z.bfloat16() @ obj.params["map"][i]).float()
    proj = (reduced / obj.params["sigma"]).view(n, -1, 64)
    step = (proj.abs().amax(-1).clamp_min(1e-7) / 7).half()
    code = (proj / step[:, :, None]).round().clamp(-7, 7).byte() + 7
    code = code.flatten(1)
    return (code[:, ::2] + 16 * code[:, 1::2]).cpu(), step.cpu()


def decode(obj, layers, packed, side):
    code, step = side
    code = code.cuda()
    z = torch.stack([code % 16, code // 16], -1).view(*step.shape, 64)
    z = ((z.float() - 7) * step.cuda()[:, :, None]).flatten(1)
    y = (z * obj.params["sigma"]).bfloat16()
    n = y.size(0)
    pos = torch.arange(n, device="cuda")
    bits = np.frombuffer(zlib.decompress(packed.numpy()), dtype=np.uint8)
    mask = torch.from_numpy(np.unpackbits(bits).reshape(36, 8, n)).cuda().bool()
    mask[:, :, :4] = mask[:, :, -4:] = True
    valid = torch.ones(1, 8, n, dtype=torch.bool, device="cuda")
    for i, (k, v, m) in enumerate(layers):
        z = (y @ obj.params["map"][i].T).view(n, 16, 128).transpose(0, 1)
        x = (z.float() * obj.params["rms"][i, :, None]) @ obj.params["inverse"][
            i
        ].float()
        x = obj.params["mean"][i, :, None] + x * obj.boost
        kp = rotary(x[:8], pos).to(k.dtype)
        vp = x[8:].to(v.dtype)
        kp[mask[i]] = k[m]
        vp[mask[i]] = v[m]
        layers[i] = (kp[None], vp[None], valid)
    return layers


def attach(obj, mode):
    d, mul = mode.split("x")
    obj.dim = int(d)
    obj.boost = float(mul)
    raw = torch.load(
        Path(os.environ["KV_WORK"]) / "latent" / "1017800" / "projection.pt",
        weights_only=True,
    )
    obj.params = dict(obj.params)
    obj.params["rms"] = raw["rms"].cuda()
    obj.params["sigma"] = raw["sigma"][: obj.dim].cuda()
    obj.params["map"] = (
        (
            raw["axis"][:, :, :, : obj.dim].cuda()
            * raw["step"][:, :, :, : obj.dim].cuda()
        )
        .view(36, -1, obj.dim)
        .bfloat16()
    )

    def selected(self, scores, ratio):
        cost = self.dim / 2 + 2 * (self.dim // 64)
        return base_select(scores, 1 / (1 / ratio - cost / 147456))

    def compressed(self, kv, qs, info):
        side = encode(self, kv)
        return base_compress(self, kv, qs, info), side

    def restored(self, packet):
        blob, side = packet
        return decode(self, base_decode(blob), blob[3], side)

    base_select = obj.select
    base_compress = obj.compress.__func__
    base_decode = obj.decompress
    obj.select = MethodType(selected, obj)
    obj.compress = MethodType(compressed, obj)
    obj.decompress = MethodType(restored, obj)
