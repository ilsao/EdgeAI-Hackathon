"""Fit residual quantizers on the new training distribution, using the transmitted latent."""

import sys
from pathlib import Path

import torch
from project import dest, original, part, root, sources

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "latent"))
from fit import kmeans


@torch.no_grad()
def run():
    torch.manual_seed(39147 + part)
    old = original()
    data = sources()
    raw = torch.load(root / "broad" / "1018500" / "proj0.pt", weights_only=True)
    dim = 256
    axis = (
        (raw["axis"][..., :dim].cuda() * raw["step"][..., :dim].cuda())
        .view(36, -1, dim)
        .bfloat16()
    )
    mean, rms, sigma = (
        raw["mean"].cuda().float(),
        raw["rms"].cuda(),
        raw["sigma"][:dim].cuda(),
    )
    n = sum(x.size(2) for x in data)
    z = torch.zeros(n, dim, device="cuda")
    own = {}
    for i in range(36):
        a = torch.cat([t[i] for t in data], 1).cuda().float()
        y = (a - mean[i, :, None]) @ old["basis"][i].cuda().float()
        if i % 16 == part:
            own[i] = y
        u = (y / rms[i, :, None]).transpose(0, 1).reshape(n, -1)
        z += (u.bfloat16() @ axis[i]).float()
    p = (z / sigma).view(n, -1, 64)
    step = (p.abs().amax(-1, True).clamp_min(1.0e-7) / 7).half()
    low = (((p / step).round().clamp(-7, 7) * step).flatten(1) * sigma).bfloat16()
    for i, y in own.items():
        approx = (low @ axis[i].T).view(n, 16, 128).transpose(0, 1).float() * rms[
            i, :, None
        ]
        delta = y - approx
        _, v = torch.linalg.eigh(delta.transpose(1, 2) @ delta / n)
        rotate = v.flip(-1).half().float()
        aligned = delta @ rotate
        out = {"rotate": rotate.half().cpu()}
        for j, basis in enumerate((delta, aligned)):
            scale = basis.square().mean(1).clamp_min(1.0e-12).pow(0.09)
            x = basis / scale[:, None]
            out[f"scale{j}"] = scale.half().cpu()
            for stream, seq in (("k", x[:8]), ("v", x[8:])):
                for g in (8, 12, 16) if stream == "k" else (6, 8, 12):
                    if j == 0 and g != (12 if stream == "k" else 8):
                        continue
                    out[f"{j}{stream}{g}"] = kmeans(seq, g)
        torch.save(out, dest / f"{i}.pt")
        print("saved", i)


if __name__ == "__main__":
    run()
