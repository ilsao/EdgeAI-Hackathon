"""Small collection of offline selection diagnostics."""

import os
from pathlib import Path

import torch


def weights():
    folder = (
        Path(os.environ["KV_WORK"])
        / "transfer"
        / os.environ.get("TRAIN_JOB", "1016848")
    )
    w = torch.cat(
        [torch.load(folder / f"{i}.pt", weights_only=True) for i in range(16)]
    ).mean(0)
    return w.mean((-1, -2)) * 288


def adjust(score, method):
    w = weights().to(score.device)[:, :, None]
    mean = score[:, :, 4:-4].mean(-1, keepdim=True).clamp_min(1e-8)
    return {
        "blend": score * w.pow(0.5),
        "boost": score * w,
        "norm": score * (w / mean).sqrt(),
        "strong": score * w / mean,
        "smooth": score * (w / mean).pow(0.25),
    }[method]


if __name__ == "__main__":
    w = weights()
    print(w)
    print(
        w.flatten().sort(descending=True).values.cumsum(0)[[1, 4, 9, 19, 39, 79]] / 288
    )
