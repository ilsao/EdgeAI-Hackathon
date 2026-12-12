"""Sparse product-coded residuals on top of a dense low-rank packet."""

import os
import zlib
from pathlib import Path
from types import MethodType

import numpy as np
import shared
import torch
from pair import rotary


def predicted(obj, side):
    code, step = side
    code = code.cuda()
    z = torch.stack([code % 16, code // 16], -1).view(*step.shape, 64)
    z = ((z.float() - 7) * step.cuda()[:, :, None]).flatten(1)
    y = (z * obj.params["sigma"]).bfloat16()
    n = y.size(0)
    pos = torch.arange(n, device="cuda")
    for i in range(36):
        z = (y @ obj.params["map"][i].T).view(n, 16, 128).transpose(0, 1)
        x = (z.float() * obj.params["rms"][i, :, None]) @ obj.params["inverse"][
            i
        ].float()
        yield rotary(x[:8], pos), x[8:]


def compress(self, kv, qs, info):
    scores = self.importance(kv, qs, info)
    side = shared.encode(self, kv)
    residual = []
    for i, (kp, vp) in enumerate(predicted(self, side)):
        pair = []
        for x, recon in zip(kv[i], (kp, vp)):
            y = x.clone()
            y[0, :, 4:-4] = (x[0, :, 4:-4].float() - recon[:, 4:-4]).bfloat16()
            pair.append(y)
        residual.append(pair)
    counts, edge, step, mask, kc, vc, kg, vg = self.pack(residual, scores, self.ratio)

    def shrink(g):
        return (10 * (g.float() / 88).log2()).round().clamp(0, 15).byte()

    return (counts, edge, step, mask, kc, vc, 16 * shrink(kg) + shrink(vg)), side


def decompress(self, packet):
    blob, side = packet
    *fields, gains = blob

    def expand(g):
        return (88 * torch.exp2(g.float() * 0.1)).round().byte()

    layers = self.restore((*fields, expand(gains // 16), expand(gains % 16)))
    n = side[0].size(0)
    bits = np.frombuffer(zlib.decompress(blob[3].numpy()), dtype=np.uint8)
    mask = torch.from_numpy(np.unpackbits(bits).reshape(36, 8, n)).cuda().bool()
    pos = torch.arange(n, device="cuda")
    for i, (kp, vp) in enumerate(predicted(self, side)):
        k, v, m = layers[i]
        lengths = m[0].sum(-1)
        sel = (pos[None, : k.size(2)] >= 4) & (
            pos[None, : k.size(2)] < lengths[:, None] - 4
        )
        for x, recon in zip((k, v), (kp, vp)):
            x[0, sel] = (x[0, sel].float() + recon[mask[i]]).bfloat16()
        if self.fill:
            row = mask[i]
            row[:, :4] = row[:, -4:] = True
            mean = self.params["mean"][i, :, None].float()
            k2 = (self.fill * 0.1 * kp + rotary(mean[:8], pos)).bfloat16()
            v2 = (0.85 * vp + mean[8:]).bfloat16()
            k2[row] = k[m]
            v2[row] = v[m]
            layers[i] = (k2[None], v2[None], torch.ones_like(row[None]))
    return layers


def attach(obj, mode):
    a, b, fill = map(int, mode.split("x"))
    shared.attach(obj, "256x1")
    directory = Path(os.environ["KV_WORK"]) / "latent" / "1017822"
    for field, filename in (("keys", f"k{a}"), ("values", f"v{b}"), ("scale", "scale")):
        obj.params[field] = torch.load(
            directory / (filename + ".pt"), weights_only=True
        ).cuda()
    # Rebind the experimental methods to the residual books, not the parent trial.
    obj.quantize = MethodType(obj.quantize.__func__, obj)
    obj.coordinates = MethodType(obj.coordinates.__func__, obj)
    obj.groups = (128 // a, 128 // b)
    obj.fill = fill
    obj.compress = MethodType(compress, obj)
    obj.decompress = MethodType(decompress, obj)
