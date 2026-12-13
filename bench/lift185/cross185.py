"""Predict unobserved residuals from other layers and heads at the same position."""

import sys

import torch
from panel176 import size
from pilot185 import trial
from shared185 import f


def kit(obj):
    data = torch.load(f.WORK / "latent/1017800/projection.pt", weights_only=True)
    sl = slice(256, 512)
    components = (
        (data["axis"][..., sl].float() * data["step"][..., sl])
        .cuda()
        .reshape(36, -1, 256)
        .bfloat16()
    )
    return components


def infer(obj, basis, packet):
    glob = obj.encode_packet.__globals__
    # Build the exact pre-affine residuals at observed positions.
    (core, _side), _detail = packet[0]
    gains = torch.frombuffer(
        bytearray(glob["zlib"].decompress(core[-1].numpy())), dtype=torch.uint8
    )

    def expand(g):
        return (88 * torch.exp2(g.float() * 0.1)).round().byte()

    sparse = obj.restore((*core[:-1], expand(gains // 16), expand(gains % 16)))
    bits = glob["zlib"].decompress(core[3].numpy())
    import numpy as np

    mask = (
        torch.from_numpy(np.unpackbits(np.frombuffer(bits, dtype=np.uint8)))
        .cuda()
        .bool()
        .reshape(36, 8, -1)
    )
    n = mask.size(-1)
    pos = torch.arange(n, device="cuda")
    totals = torch.zeros(n, basis.size(-1), device="cuda")
    diag = torch.zeros_like(totals)
    for i, (k, v, m) in enumerate(sparse):
        sel = mask[i]
        lengths = m[0].sum(-1)
        content = (pos[None, : k.size(2)] >= 4) & (
            pos[None, : k.size(2)] < lengths[:, None] - 4
        )
        delta = k.new_zeros(16, n, 128)
        delta[:8][sel] = k[0, content]
        delta[8:][sel] = v[0, content]
        raw = torch.cat([glob["deproject"](delta[:8].float(), pos), delta[8:].float()])
        x = (raw - obj.params["mean"][i, :, None]) * sel.repeat(2, 1)[:, :, None]
        z = (x @ obj.params["basis"][i].float()) / obj.params["rms"][i, :, None]
        totals += (z.transpose(0, 1).reshape(n, -1).bfloat16() @ basis[i]).float()
        power = basis[i].float().square().view(16, 128, -1).sum(1)
        diag += sel.repeat(2, 1).T.float() @ power
    return totals, diag, mask


def add(obj, basis, rec, proj, mask, low, high):
    pos = torch.arange(mask.size(-1), device="cuda")
    out = []
    for i, (k, v, m) in enumerate(rec):
        raw = (
            (proj.bfloat16() @ basis[i, :, : proj.size(1)].T)
            .view(len(pos), 16, 128)
            .transpose(0, 1)
        )
        pred = (raw.float() * obj.params["rms"][i, :, None]) @ obj.params["inverse"][
            i
        ].float()
        w = torch.where(mask[i], high, low)[:, :, None]
        dk = obj.encode_packet.__globals__["rotary"](pred[:8], pos)
        out.append(
            ((k.float() + w * dk).bfloat16(), (v.float() + w * pred[8:]).bfloat16(), m)
        )
    return out


def variants(obj, basis, kv, queries, ids, rec, row):
    inner = obj.inner_packet(row["packet"])
    totals, diag, mask = infer(obj, basis, inner)
    for name, width, reg, scale, selected in [
        ("small", 96, 0.25, 0.5, 0.0),
        ("wide", 256, 0.25, 0.5, 0.0),
        ("strong", 256, 0.15, 0.8, 0.0),
        ("mixed", 256, 0.25, 0.75, 0.25),
        ("inverse", 256, 0.25, -0.5, 0.0),
    ]:
        latent = totals[:, :width] / (diag[:, :width] + reg)
        yield (
            name,
            add(obj, basis, rec, latent, mask, scale, selected),
            size(row["packet"]),
            {},
        )


if __name__ == "__main__":
    trial(sys.argv[1], sys.argv[2], int(sys.argv[3]), "delay", variants, kit)
