"""Per-head residual and neighboring-context calibration, trained only on artificial material."""

import os
import zlib
from pathlib import Path
from types import MethodType

import numpy as np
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


def shared(obj, side):
    code, step = side
    code = code.cuda()
    z = torch.stack([code % 16, code // 16], -1).view(*step.shape, 64)
    z = ((z.float() - 7) * step.cuda()[:, :, None]).flatten(1)
    y = (z * obj.params["sigma"]).bfloat16()
    for i in range(36):
        z = (y @ obj.params["map"][i].T).view(y.size(0), 16, 128).transpose(0, 1)
        yield (z.float() * obj.params["rms"][i, :, None]) @ obj.params["inverse"][
            i
        ].float()


def components(obj, packet, layers):
    bits = np.frombuffer(zlib.decompress(packet[0][3].numpy()), dtype=np.uint8)
    masks = torch.from_numpy(np.unpackbits(bits).reshape(36, 8, -1)).cuda().bool()
    pos = torch.arange(masks.size(2), device="cuda")
    for i, z in enumerate(shared(obj, packet[1])):
        k, v, _ = layers[i]
        sel = masks[i].repeat(2, 1)
        mean = obj.params["mean"][i, :, None].float()
        x = torch.cat((rotary(k[0], pos, True), v[0].float()))
        # The restored value already includes the head's offline output multiplier.
        s = obj.params["adjust"][i].transpose(1, 2).reshape(16, 2)
        gain = torch.where(sel, s[:, 1, None], s[:, 0, None])[:, :, None]
        proj = z * gain
        # Estimate what is missing when the correction is not stored.
        nominal = torch.where(
            sel,
            1.0,
            torch.where(torch.arange(16, device="cuda")[:, None] < 8, 0.70, 0.85),
        )
        innovation = (x - gain * mean - nominal[:, :, None] * proj) * sel[:, :, None]
        level = (z.square().mean(-1) + 1.0e-10).log()
        std, avg = torch.std_mean(level[:, 4:-4], 1, keepdim=True)
        strength = ((level - avg) / std.clamp_min(0.1)).clamp(-2, 2)
        yield x.bfloat16(), proj.bfloat16(), innovation.bfloat16(), sel, strength


def calibrated(parts, layers, weights):
    out = []
    n = layers[0][0].size(2)
    pos = torch.arange(n, device="cuda")
    for i, (x, proj, err, sel, level) in enumerate(parts):
        # Per channel of the correction, learn separate high and low multipliers.
        low, high = weights[i].unbind(1)
        c = torch.where(sel[:, :, None], high[:, None], low[:, None])
        coeff = (c[:, :, :5] + level[:, :, None] * c[:, :, 5:] * 0.4).bfloat16()
        y = x + (
            x * coeff[:, :, 0, None]
            + proj * coeff[:, :, 1, None]
            + err * coeff[:, :, 2, None]
            + proj.roll(1, 1) * coeff[:, :, 3, None]
            + proj.roll(-1, 1) * coeff[:, :, 4, None]
        )
        k, v, m = layers[i]
        pair = []
        for a, b in ((k, rotary(y[:8], pos).bfloat16()), (v, y[8:])):
            pair.append(torch.cat((a[:, :, :4], b[None, :, 4:-4], a[:, :, -4:]), 2))
        out.append((*pair, m))
    return out


def load(folder, scale, epoch=-1):
    pieces = [
        torch.load(folder / f"{i}.pt", weights_only=True)[epoch] for i in range(16)
    ]
    return 0.15 * (torch.stack(pieces).mean(0) * scale).tanh().cuda()


def attach(obj, strength):
    folder = Path(os.environ["KV_WORK"]) / "broad" / os.environ["TUNE_JOB"]
    obj.params["blend"] = load(folder, float(strength))
    decode = obj.decompress

    @torch.inference_mode()
    def decompress(self, packet):
        layers = decode(packet)
        return calibrated(
            components(self, packet, layers), layers, self.params["blend"]
        )

    obj.decompress = MethodType(decompress, obj)
