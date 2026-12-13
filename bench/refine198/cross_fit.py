"""Fit and serialize low-rank residual transfer from calibration data only."""

import json
import sys

import torch
from cross_train import HERE, folder
from shared185 import OLD


def stats(root, split):
    xx = torch.zeros(4896, 4896, device="cuda")
    xy = torch.zeros(36, 4896, 2048, device="cuda")
    yy = torch.zeros(36, 2, device="cuda")
    n = 0
    for i in split:
        a, b, c, d = torch.load(
            root / f"moment{i}.pt", map_location="cuda", weights_only=True
        )
        xx.add_(a)
        xy.add_(b)
        yy.add_(c)
        n += d
        del a, b, c
    return xx / n, xy.transpose(0, 1).reshape(4896, -1) / n, yy.sum(0) / n, n


def compact(a, b):
    sa = (a.abs().amax(0, True).clamp_min(1.0e-7) / 127).half().clamp_min(1.0e-7)
    qa = (a / sa).round().clamp(-127, 127).to(torch.int8)
    x = b.view(len(b), -1, 64)
    s = x.abs().amax(-1, True).clamp_min(1.0e-6) / 7
    for _ in range(4):
        z = (x / s).round().clamp(-7, 7)
        s = ((z * x).sum(-1, True) / z.square().sum(-1, True).clamp_min(1)).clamp_min(
            1.0e-7
        )
    sb = s.half()
    q = ((x / sb).round().clamp(-7, 7) + 7).byte()
    qb = q[:, :, ::2] + 16 * q[:, :, 1::2]
    return {
        k: t.cpu().contiguous()
        for k, t in zip(["cross_a", "cross_s", "cross_b", "cross_t"], (qa, sa, qb, sb))
    }


def unpack(p):
    a = p["cross_a"].cuda().float() * p["cross_s"].cuda()
    z = p["cross_b"].cuda()
    b = (torch.stack([z % 16, z // 16], -1).flatten(2).float() - 7) * p[
        "cross_t"
    ].cuda()
    return a, b.flatten(1)


def metrics(ab, x, y, yy):
    a, b = ab
    g = a.T @ x @ a
    cross = ((a.T @ y) * b).view(len(b), 36, 2, 1024).sum((0, 1, 3))
    cost = ((g @ b) * b).view(len(b), 36, 2, 1024).sum((0, 1, 3))
    return {
        "target": yy.tolist(),
        "explained": ((2 * cross - cost) / yy).tolist(),
        "scale": (cross / cost).tolist(),
    }


def fit(job):
    root = folder(job)
    xx, xy, yy, n = stats(root, range(14))
    xv, yv, vv, nv = stats(root, range(14, 16))
    x = xx + 0.08 * torch.eye(len(xx), device=xx.device)
    l = torch.linalg.cholesky(x)
    c = torch.linalg.solve_triangular(l, xy, upper=False)
    _, q = torch.linalg.eigh(c @ c.T)
    u = q[:, -80:].flip(-1)
    left = torch.linalg.solve_triangular(l.T, u, upper=True)
    right = u.T @ c
    packed = compact(left, right)
    ab = unpack(packed)
    asset = torch.load(
        OLD.parent / "spectrum197/assets.pt", map_location="cpu", weights_only=True
    )
    assert not set(packed) & set(asset)
    torch.save({**asset, **packed}, root / "assets.pt")
    torch.save(packed, root / "cross.pt")
    size = (root / "assets.pt").stat().st_size
    result = {
        "source": job,
        "tokens": n,
        "held_tokens": nv,
        "size": size,
        "fit": metrics(ab, xx, xy, yy),
        "held": metrics(ab, xv, yv, vv),
        "held_float": metrics((left, right), xv, yv, vv),
    }
    print(result)
    (HERE / "results/cross-fit.json").write_text(json.dumps(result, indent=2) + "\n")
    assert size <= 100 * 2**20


if __name__ == "__main__":
    fit(sys.argv[1])
