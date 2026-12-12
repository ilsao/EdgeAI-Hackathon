"""Send a quantized document-specific shift for entries without a residual."""

import sys
from pathlib import Path
from types import MethodType

import torch
from correct import high_mask

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "latent"))
from pair import rotary
from residual import predicted


def offsets(obj, kv, packet, blocks):
    mask = high_mask(packet)
    n = mask.size(2)
    pos = torch.arange(n, device="cuda")
    part = (pos * blocks) // n
    m = torch.nn.functional.one_hot(part, blocks).T.float()
    mask[:, :, :4] = mask[:, :, -4:] = True
    shifts = []
    for i, (kp, vp) in enumerate(predicted(obj, packet[1])):
        k = rotary(kv[i][0][0].float() - kp * obj.fill * 0.1, pos, True)
        v = kv[i][1][0].float() - vp * 0.85
        x = torch.cat((k, v)) - obj.params["mean"][i, :, None].float()
        alpha = m[None] * (~mask[i])[:, None]
        shift = alpha.repeat(2, 1, 1) @ x / (alpha.sum(-1, True) + 48).repeat(2, 1, 1)
        shifts.append(shift)
    y = torch.stack(shifts)
    step = (y.abs().amax(-1, True).clamp_min(1.0e-5) / 7).half()
    z = (y / step).round().clamp(-7, 7).byte() + 7
    return (z[..., ::2] + 16 * z[..., 1::2]).cpu(), step.cpu()


def shifted(obj, layers, packet, delta, strength):
    mask = high_mask(packet)
    n = mask.size(2)
    mask[:, :, :4] = mask[:, :, -4:] = True
    pos = torch.arange(n, device="cuda")
    code, step = delta
    code = code.cuda()
    z = torch.stack([code % 16, code // 16], -1).flatten(-2)
    shift = (z.float() - 7) * step.cuda() * strength
    part = (pos * shift.size(2)) // n
    for i, (k, v, _) in enumerate(layers):
        a, b = shift[i, :, part].chunk(2, 0)
        for j, x in enumerate((rotary(a, pos), b)):
            weight = obj.params["adjust"][i, j, 0, :, None] * (~mask[i])
            layers[i][j][0].add_(x * weight[:, :, None])
    return layers


def attach(obj, blocks, strength):
    encode, decode = obj.compress, obj.decompress
    # Charge the exact 4-bit shift and step rate, allowing for tensor framing.
    select = obj.select

    def budget(self, scores, ratio):
        extra = (36 * 16 * blocks * 66 + 1024) / scores.size(-1)
        return select(scores, 1 / (1 / ratio - extra / 147456))

    @torch.inference_mode()
    def compress(self, kv, queries, info):
        packet = encode(kv, queries, info)
        return packet, offsets(self, kv, packet, blocks)

    @torch.inference_mode()
    def decompress(self, data):
        packet, delta = data
        return shifted(self, decode(packet), packet, delta, strength)

    obj.compress = MethodType(compress, obj)
    obj.decompress = MethodType(decompress, obj)
    obj.select = MethodType(budget, obj)
