"""Independent calibration of the two precisions."""

import os
import zlib
from pathlib import Path
from types import MethodType

import numpy as np
import torch


def adjust(layers, mask, scale):
    results = []
    for i, (k, v, m) in enumerate(layers):
        pair = []
        for j, x in enumerate((k, v)):
            weights = torch.where(
                mask[i, :, 4:-4], scale[i, j, 1, :, None], scale[i, j, 0, :, None]
            )
            middle = x[:, :, 4:-4] * weights[None, :, :, None]
            pair.append(torch.cat((x[:, :, :4], middle.to(x.dtype), x[:, :, -4:]), 2))
        results.append((*pair, m))
    return results


def attach(obj, strength):
    base = obj.decompress
    path = Path(os.environ["KV_WORK"]) / "latent" / os.environ["SCALE_JOB"]
    weights = (
        torch.stack(
            [torch.load(path / f"{i}.pt", weights_only=True)[-1] for i in range(16)]
        )
        .mean(0)
        .cuda()
    )
    obj.params = dict(obj.params)
    obj.params["adjust"] = (0.2 * (weights * float(strength)).tanh()).exp()

    def decompress(self, packet):
        layers = base(packet)
        bits = np.frombuffer(zlib.decompress(packet[0][3].numpy()), dtype=np.uint8)
        mask = torch.from_numpy(np.unpackbits(bits).reshape(36, 8, -1)).cuda().bool()
        return adjust(layers, mask, self.params["adjust"])

    obj.decompress = MethodType(decompress, obj)
