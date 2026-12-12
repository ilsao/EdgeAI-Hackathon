"""Fit activation dictionaries on a blend of generated prose, records and Python."""

import os
from pathlib import Path

import torch

root = Path(os.environ["KV_WORK"])
dest = root / "broad" / os.environ["SLURM_ARRAY_JOB_ID"]
dest.mkdir(exist_ok=True, parents=True)
part = int(os.environ["SLURM_ARRAY_TASK_ID"])


def sources():
    return [
        torch.load(root / "broad" / "1018484" / f"{i}.pt", weights_only=True, mmap=True)
        for i in range(16)
    ] + [
        torch.load(root / "transfer" / j / f"{i}.pt", weights_only=True, mmap=True)[0]
        for j in ("1016884", "1017008")
        for i in range(16)
    ]


def original():
    return torch.load(
        Path(__file__).resolve().parents[2] / "highrate/submissions/latent/assets.pt",
        weights_only=True,
    )


@torch.no_grad()
def project():
    torch.manual_seed(723366)
    old = original()
    data = sources()
    n = sum(x.size(2) for x in data)
    z = torch.empty(n, 36, 16, 128, dtype=torch.bfloat16, device="cuda")
    scale = torch.empty(36, 16, 128, device="cuda")
    mean = torch.empty_like(scale)
    weights = old["sensitivity"].float().cuda().clamp_min(1.0e-7)
    weights = (weights / weights.mean()).clamp(0.05, 16).pow((0.0, 0.35, 0.2)[part])
    for layer in range(36):
        x = torch.cat([s[layer] for s in data], 1).cuda().float()
        mu = x.mean(1).half().float()
        mean[layer] = mu
        y = (x - mu[:, None]) @ old["basis"][layer].cuda().float()
        rms = y.square().mean(1).clamp_min(1e-12).sqrt()
        channel = rms ** (0.3, 0.16, 0.3)[part]
        head = (y / channel[:, None]).square().mean((1, 2)).sqrt().clamp_min(1.0e-6)
        scale[layer] = head[:, None] * channel / weights[layer].repeat(2)[:, None]
        z[:, layer] = (y / scale[layer, :, None]).transpose(0, 1)
    z = z.flatten(1)
    energy = sum(
        b.float().square().mean().item() * len(b) / len(z) for b in z.split(1024)
    ) * z.size(1)
    q = torch.randn(z.size(1), 1280, device="cuda")
    for _ in range(7):
        q = torch.linalg.qr(q, mode="reduced")[0].bfloat16()
        p = z @ q
        print("energy", p.float().square().mean().item() * q.size(1) / energy)
        q = (z.T @ p).float()
    q = torch.linalg.qr(q, mode="reduced")[0]
    p = (z @ q.bfloat16()).float()
    eig, v = torch.linalg.eigh(p.T @ p / n)
    sigma = eig.flip(0)[:1024].sqrt()
    m = (q @ v.flip(1)[:, :1024]).view(36, 16, 128, -1)
    step = m.abs().amax(2, keepdim=True).clamp_min(1.0e-8) / 127
    axis = (m / step).round().clamp(-127, 127).to(torch.int8)
    print("coverage", (sigma.square().cumsum(0)[127::128] / energy).tolist())
    torch.save(
        {
            "axis": axis.cpu(),
            "step": step.half().cpu(),
            "sigma": sigma.cpu(),
            "rms": scale.cpu(),
            "mean": mean.half().cpu(),
        },
        dest / f"proj{part}.pt",
    )


if __name__ == "__main__":
    project()
