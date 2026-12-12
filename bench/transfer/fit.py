"""Fit logit-aware product codebooks on synthetic records and Python source."""

import os
import sys
from pathlib import Path

import torch
from sensitivity import weights
from synthetic import make

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
sys.path.insert(0, str(HERE.parent / "highrate"))
from common import WORK, load_model, prefill, tokenizer
from train import corpus

root = WORK / "transfer"
job = os.environ["SLURM_ARRAY_JOB_ID"]
shard = int(os.environ["SLURM_ARRAY_TASK_ID"])
out = root / job
out.mkdir(exist_ok=True, parents=True)


def rotate(x, pos):
    freq = pos.float()[:, None] * 1e6 ** (-torch.arange(0, 128, 2, device="cuda") / 128)
    cs, sn = freq.cos(), freq.sin()
    a, b = x.float().chunk(2, -1)
    return torch.cat((a * cs - b * sn, b * cs + a * sn), -1)


def collect():
    tok, model = tokenizer(), load_model()
    torch.manual_seed(31 + shard)
    xs, stats = [], []
    for i in range(shard, 80, 16):
        if "PROSE_JOB" in os.environ and i >= 32:
            from prose import make as article

            ids = torch.tensor([article(tok, i, 7719643)[0][:6144]], device="cuda")
        elif i < 32:
            ids = torch.tensor(
                [make(tok, i, int(os.getenv("DATA_SEED", "7671621")))[0][:6144]],
                device="cuda",
            )
        else:
            ids = tok(
                corpus(i + 344), return_tensors="pt", truncation=True, max_length=6144
            ).input_ids.cuda()
        _, kv, qs = prefill(model, ids, 512)
        pos = 8 + torch.randperm(ids.size(1) - 8, device="cuda")[:256]
        future = torch.randint(0, 16384, (512,), device="cuda")
        vq, stats_q = [], []
        for (k, v), q in zip(kv, qs):
            back = rotate(k[0, :, pos], -pos)
            vq.append(torch.cat((back, v[0, :, pos].float())).half())
            q = rotate(
                q[0],
                future - torch.arange(ids.size(1) - 512, ids.size(1), device="cuda"),
            ).reshape(8, -1, 128)
            stats_q.append(q.transpose(1, 2) @ q / q.size(1))
        xs.append(torch.stack(vq).cpu())
        stats.append(torch.stack(stats_q).cpu())
        del kv, qs
    torch.save((torch.cat(xs, 2), torch.stack(stats).mean(0)), out / f"{shard}.pt")


def fit(directory):
    torch.manual_seed(917 + shard)
    states = [
        torch.load(root / directory / f"{i}.pt", mmap=True, weights_only=True)
        for i in range(16)
    ]
    if "EXTRA" in os.environ:
        states.extend(
            [
                torch.load(
                    root / os.environ["EXTRA"] / f"{i}.pt", mmap=True, weights_only=True
                )
                for i in range(16)
            ]
        )
    for layer in range(shard, 36, 16):
        x = torch.cat([t[layer] for t, _ in states], 1).cuda().float()
        cov = torch.stack([t[layer] for _, t in states]).mean(0).cuda()
        # A small isotropic floor limits amplification for unseen queries.
        eig, basis = torch.linalg.eigh(cov)
        val = (eig.clamp_min(0) / eig.mean(-1, keepdim=True) + 0.15).sqrt()
        a = torch.eye(128, device="cuda").expand(16, -1, -1).clone()
        a[:8] = (basis * val[:, None]) @ basis.transpose(1, 2)
        mean = x.mean(1)
        y = (x - mean[:, None]) @ a
        _, pca = torch.linalg.eigh(y.transpose(1, 2) @ y)
        enc = a @ pca.flip(-1)
        dec = torch.linalg.inv(enc)
        raw = (x - mean[:, None]) @ enc
        rms = raw.square().mean(1).clamp_min(1e-12).sqrt()
        scale = rms ** float(os.getenv("POWER", "0.18"))
        z = raw / scale[:, None]
        d = int(os.getenv("GROUP", "8"))
        data = (
            z.reshape(16, -1, d, 128 // d).permute(0, 3, 1, 2).reshape(-1, z.size(1), d)
        )
        books = []
        for block in data.split(32):
            centers = block[
                :, torch.randperm(block.size(1), device="cuda")[:256]
            ].clone()
            for epoch in range(24):
                batch = block[:, torch.randperm(block.size(1), device="cuda")[:8192]]
                index = (
                    2 * (batch @ centers.transpose(1, 2))
                    - centers.square().sum(-1)[:, None]
                ).argmax(-1)
                freq = torch.zeros_like(centers[:, :, :1])
                freq.scatter_add_(
                    1, index[:, :, None], torch.ones_like(batch[:, :, :1])
                )
                sums = torch.zeros_like(centers).scatter_add_(
                    1, index[:, :, None].expand_as(batch), batch
                )
                centers = torch.where(freq > 0, sums / freq.clamp_min(1), centers)
            books.append(centers.half().cpu())
        params = {
            "mean": mean,
            "basis": enc,
            "inverse": dec,
            "scale": scale,
            "book": torch.cat(books).reshape(16, 128 // d, 256, d),
        }
        torch.save({k: v.half().cpu() for k, v in params.items()}, out / f"{layer}.pt")
        print("fitted", layer)


def join(directory):
    parts = [
        torch.load(root / directory / f"{i}.pt", weights_only=True) for i in range(36)
    ]
    params = {k: torch.stack([p[k] for p in parts]) for k in parts[0]}
    params["sensitivity"] = weights()
    print(
        "sensitivity quantiles",
        params["sensitivity"].quantile(torch.linspace(0, 1, 11)),
    )
    torch.save(params, out / "assets.pt")


if __name__ == "__main__":
    with torch.inference_mode():
        {"collect": collect, "fit": fit, "join": join}[sys.argv[1]](*sys.argv[2:])
