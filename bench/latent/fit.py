"""Fisher-weighted PQ training at fixed total rate. Layer-parallel Slurm job."""

import os
import sys
from pathlib import Path

import torch

root = Path(os.environ["KV_WORK"])
out = root / "latent" / os.environ["SLURM_ARRAY_JOB_ID"]
out.mkdir(exist_ok=True, parents=True)
shard = int(os.environ["SLURM_ARRAY_TASK_ID"])


def kmeans(x, groups):
    # Truncate just the smallest principal components when 128 is not divisible by groups.
    width = x.size(-1) // groups
    part = x[:, :, : groups * width].reshape(8, -1, width, groups)
    data = part.permute(0, 3, 1, 2).reshape(8 * groups, -1, width)
    books = []
    for batch in data.split(24):
        c = batch[:, torch.randperm(batch.size(1), device="cuda")[:256]].clone()
        for _ in range(28):
            block = batch[:, torch.randperm(batch.size(1), device="cuda")[:8192]]
            ids = (
                2 * (block @ c.transpose(1, 2)) - c.square().sum(-1)[:, None]
            ).argmax(-1)
            mass = torch.zeros_like(c[:, :, :1]).scatter_add_(
                1, ids[:, :, None], torch.ones_like(block[:, :, :1])
            )
            sums = torch.zeros_like(c).scatter_add_(
                1, ids[:, :, None].expand_as(block), block
            )
            c = torch.where(mass > 0, sums / mass.clamp_min(1), c)
        books.append(c.half().cpu())
    return torch.cat(books).reshape(8, groups, 256, width)


@torch.no_grad()
def fit(stats):
    torch.manual_seed(37481 + shard)
    states = [
        torch.load(root / "transfer" / d / f"{i}.pt", weights_only=True, mmap=True)
        for d in ("1016884", "1017008")
        for i in range(16)
    ]
    matrices = [
        torch.load(root / "latent" / stats / f"{i}.pt", weights_only=True, mmap=True)
        for i in range(16)
    ]
    for layer in range(shard, 36, 16):
        x = torch.cat([t[layer] for t, _ in states], 1).cuda().float()
        f = torch.stack([g[layer] for g in matrices]).cuda().sum(0)
        eig, basis = torch.linalg.eigh(f)
        eig = eig.clamp_min(0) / eig.mean(-1, keepdim=True).clamp_min(1e-10)
        print(
            layer,
            "top 16 share",
            eig[:8, -16:].sum().item() / 1024,
            eig[8:, -16:].sum().item() / 1024,
        )
        # Preserve signal outside the measured gradient subspace.
        weight = (eig + float(os.getenv("FLOOR", "0.20"))).sqrt()
        a = (basis * weight[:, None]) @ basis.transpose(1, 2)
        mean = x.mean(1)
        if os.getenv("JOINT"):
            # Balance the energies before decorrelating K and V together.
            energy = (
                ((x - mean[:, None]) @ a).square().mean((1, 2)).sqrt().clamp_min(1e-7)
            )
            a = a / energy[:, None, None]
            a[:8] *= float(os.environ["JOINT"])
            pair = torch.zeros(8, 256, 256, device="cuda")
            pair[:, :128, :128] = a[:8]
            pair[:, 128:, 128:] = a[8:]
            x = torch.cat((x[:8], x[8:]), -1)
            joint = x - x.mean(1, keepdim=True)
            y = joint @ pair
            _, v = torch.linalg.eigh(y.transpose(1, 2) @ y)
            proj = (pair @ v.flip(-1)).half().float()
            raw = joint @ proj
            scale = raw.square().mean(1).clamp_min(1e-12).pow(0.09)
            book = kmeans(raw / scale[:, None], 24)
            torch.save(
                {
                    "mean": mean.half().cpu(),
                    "basis": proj.half().cpu(),
                    "metric": a.half().cpu(),
                    "scale": scale.half().cpu(),
                    "book": book,
                },
                out / f"{layer}.pt",
            )
            print("paired", layer)
            continue
        y = (x - mean[:, None]) @ a
        _, pca = torch.linalg.eigh(y.transpose(1, 2) @ y)
        enc = a @ pca.flip(-1)
        dec = torch.linalg.inv(enc)
        raw = (x - mean[:, None]) @ enc
        rms = raw.square().mean(1).clamp_min(1e-12).sqrt()
        scale = rms ** float(os.getenv("POWER", "0.18"))
        z = raw / scale[:, None]
        result = {
            k: v.half().cpu()
            for k, v in {
                "mean": mean,
                "basis": enc,
                "inverse": dec,
                "scale": scale,
            }.items()
        }
        for stream, seq in (("k", z[:8]), ("v", z[8:])):
            for groups in (8, 12, 16):
                result[stream + str(groups)] = kmeans(seq, groups)
        torch.save(result, out / f"{layer}.pt")
        print("fitted", layer)


def join(job):
    parts = [
        torch.load(root / "latent" / job / f"{i}.pt", weights_only=True)
        for i in range(36)
    ]
    for k in parts[0]:
        t = torch.stack([x[k] for x in parts])
        assert t.isfinite().all()
        torch.save(t, out / (k + ".pt"))


if __name__ == "__main__":
    {"fit": fit, "join": join}[sys.argv[1]](sys.argv[2])
