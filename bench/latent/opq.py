"""Fit orthogonal rotations to reduce Fisher-metric product code distortion."""

import sys

import torch
from fit import out, root, shard


def optimize(raw, groups):
    h, n, _ = raw.shape
    width = 128 // groups
    length = width * groups
    # Cut the least sensitive dimensions before learning the orthogonal rotation.
    x = raw[:, :, :length]
    x = x / x.square().mean((1, 2), keepdim=True).sqrt().clamp_min(1e-6)
    rot = torch.eye(length, device=x.device).repeat(h, 1, 1)
    book = None
    for step in range(13):
        # Refit each subquantizer, then solve orthogonal Procrustes with fixed codes.
        ids = torch.randperm(n, device=x.device)[:12288]
        sample = x[:, ids]
        z = (
            (sample @ rot)
            .view(h, -1, width, groups)
            .permute(0, 3, 1, 2)
            .reshape(h * groups, -1, width)
        )
        if book is None:
            book = z[:, :256].clone()
        old = []
        recon = []
        for batch, c in zip(z.split(24), book.split(24)):
            idx = torch.arange(batch.size(0), device=x.device)
            for _ in range(10 if step == 0 else 3):
                code = (
                    2 * (batch @ c.transpose(1, 2)) - c.square().sum(-1)[:, None]
                ).argmax(-1)
                mass = torch.zeros_like(c[:, :, :1]).scatter_add_(
                    1, code[:, :, None], torch.ones_like(batch[:, :, :1])
                )
                sums = torch.zeros_like(c).scatter_add_(
                    1, code[:, :, None].expand_as(batch), batch
                )
                c = torch.where(mass > 0, sums / mass.clamp_min(1), c)
            old.append(c)
            recon.append(c[idx[:, None], code])
        book = torch.cat(old)
        pred = (
            torch.cat(recon)
            .view(h, groups, -1, width)
            .permute(0, 2, 3, 1)
            .reshape(h, -1, length)
        )
        if step in (0, 12):
            print("mse", groups, step, float((pred - sample @ rot).square().mean()))
        u, _s, vh = torch.linalg.svd(sample.transpose(1, 2) @ pred, full_matrices=False)
        rot = u @ vh
    full = torch.eye(128, device=x.device).repeat(h, 1, 1)
    full[:, :length, :length] = rot
    gain = raw[:, :, :length].square().mean((1, 2)).sqrt().clamp_min(1e-6)
    return full, (book.view(h, groups, 256, width) * gain[:, None, None, None]).half()


@torch.no_grad()
def run(job):
    torch.manual_seed(4212 + shard)
    data = [
        torch.load(root / "transfer" / d / f"{i}.pt", weights_only=True, mmap=True)
        for d in ("1016884", "1017008")
        for i in range(16)
    ]

    def load(key):
        return torch.load(
            root / "latent" / job / (key + ".pt"), weights_only=True, mmap=True
        )

    mu, transform = load("mean"), load("basis")
    for layer in range(shard, 36, 16):
        mean = mu[layer].cuda().float()
        enc = transform[layer].cuda().float()
        raw = (
            torch.cat([t[layer] for t, _ in data], 1).cuda().float() - mean[:, None]
        ) @ enc
        result = {"mean": mu[layer], "scale": torch.ones_like(mu[layer])}
        for g in (12, 16, 8):
            rot, book = optimize(raw, g)
            proj = (enc @ rot).half()
            result[f"basis{g}"] = proj.cpu()
            result[f"inverse{g}"] = torch.linalg.inv(proj.float()).half().cpu()
            result[f"k{g}"] = book[:8].clone().cpu()
            result[f"v{g}"] = book[8:].clone().cpu()
        torch.save(result, out / f"{layer}.pt")
        print("layer", layer)


if __name__ == "__main__":
    run(sys.argv[1])
