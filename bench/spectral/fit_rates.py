"""Learn PQ books on the innovation after low-rate cross-layer prediction."""

import os
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).parent.parent / "latent"))
from fit import kmeans, root, shard

out = root / "spectral" / os.environ["SLURM_ARRAY_JOB_ID"]
out.mkdir(exist_ok=True, parents=True)


@torch.no_grad()
def run(dim):
    torch.manual_seed(6937 + shard)
    states = [
        torch.load(root / "transfer" / d / f"{i}.pt", weights_only=True, mmap=True)
        for d in ("1016884", "1017008")
        for i in range(16)
    ]

    def load(k):
        return (
            torch.load(root / "latent" / "1017599" / (k + ".pt"), weights_only=True)
            .cuda()
            .float()
        )

    basis, mean = load("basis"), load("mean")
    raw = torch.load(root / "latent" / "1017800" / "projection.pt", weights_only=True)

    axis = (
        (raw["axis"][:, :, :, :dim].cuda() * raw["step"][:, :, :, :dim].cuda())
        .view(36, -1, dim)
        .bfloat16()
    )
    rms, sigma = raw["rms"].cuda(), raw["sigma"][:dim].cuda()
    n = sum(t.size(2) for t, _ in states)
    proj = torch.zeros(n, dim, device="cuda")
    src = {}
    for i in range(36):
        a = torch.cat([t[i] for t, _ in states], 1).cuda().float()
        y = (a - mean[i, :, None]) @ basis[i]
        if i % 16 == shard:
            src[i] = y
        z = (y / rms[i, :, None]).transpose(0, 1).reshape(n, -1)
        proj += (z.bfloat16() @ axis[i]).float()
    proj = (proj / sigma).view(n, -1, 64)
    step = (proj.abs().amax(-1).clamp_min(1e-7) / 7).half()
    z = (proj / step[:, :, None]).round().clamp(-7, 7) * step[:, :, None]
    low = (z.flatten(1) * sigma).bfloat16()
    for layer, y in src.items():
        approx = (low @ axis[layer].T).view(n, 16, 128).transpose(0, 1).float() * rms[
            layer, :, None
        ]
        diff = y - approx
        print(
            "relative error",
            layer,
            float((diff.square().mean((1, 2)) / y.square().mean((1, 2))).mean()),
        )
        scale = diff.square().mean(1).clamp_min(1e-12).pow(0.09)
        z = diff / scale[:, None]
        result = {"scale": scale.half().cpu()}
        for stream, seq in (("k", z[:8]), ("v", z[8:])):
            for groups in (
                (4, 6, 8, 10, 12)
                if os.getenv("SMALL")
                else ((8, 12) if stream == "k" else (8,))
            ):
                result[stream + str(groups)] = kmeans(seq, groups)
        torch.save(result, out / f"{dim}-{layer}.pt")


if __name__ == "__main__":
    for dim in map(int, os.getenv("DIMS", "128/384/512").split("/")):
        run(dim)
