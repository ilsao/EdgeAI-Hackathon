"""Select by the preregistered synthetic rule and assemble static tensors."""

import json
import os
import sys
from pathlib import Path

import torch

here = Path(__file__).resolve().parent
root = Path(os.environ["KV_WORK"]) / "transfer"


def load(job):
    return torch.load(root / job / "assets.pt", weights_only=True, map_location="cpu")


def rank(jobs):
    ranking = []
    prefix = None
    for job in jobs:
        rows = [
            row
            for i in range(16)
            for row in json.loads((root / job / f"{i}.json").read_text())
        ]
        assert sorted(r["id"] for r in rows) == list(range(48))
        same = [(r["sha"], r["base"]) for r in rows]
        if prefix is None:
            prefix = same
        assert prefix == same
        for name in rows[0]["arms"]:
            data = [r["arms"][name] for r in rows]

            def correct(start, end, rows=rows, name=name):
                return sum(
                    sum(r["arms"][name]["points"])
                    for r in rows
                    if start <= r["id"] < end
                )

            ratio = sum(r["raw"] for r in rows) / sum(a["bytes"] for a in data)
            if round(ratio, 2) <= 173.43:
                continue
            ranking.append(
                {
                    "name": name,
                    "job": job,
                    "ratio": ratio,
                    "correct": correct(0, 48),
                    "prose": correct(0, 32),
                    "dense": correct(32, 48),
                    "agreement": sum(sum(a["agree"]) for a in data),
                }
            )
    return sorted(
        ranking, key=lambda r: (r["correct"], r["agreement"], r["ratio"]), reverse=True
    )


def build(name):
    old = load(os.getenv("BASE_JOB", "1016917"))
    if name.startswith("v3"):
        _, mix, weight, feature = name.split("-")
        assets = load(os.getenv("NEW_JOB", "1017026"))
        if mix == "mix":
            assets["sensitivity"] = (assets["sensitivity"] * old["sensitivity"]).sqrt()
        if mix == "oldhead":
            assets["sensitivity"] = old["sensitivity"]
        dims, gain, digits = "11", "1_0.75", 2.5
    else:
        assets = old
        if name.startswith("v2"):
            _, dims, weight, norm = name.split("-")
            assert norm == weight + "d"
            gain, digits, feature = "1_0.75", 2.5, "base"
        else:
            _, dims, weight, gain, digits, feature = name.split("-")
    assets["keys"] = assets["book"][:, :8].clone()
    if dims == "12":
        assets["values"] = load(os.getenv("LOW_JOB", "1016973"))["book"][:, 8:].clone()
    else:
        assert dims == "11"
        assets["values"] = assets["book"][:, 8:].clone()
    del assets["book"]
    return assets, {
        "gain": list(map(float, gain.split("_"))),
        "groups": [8 * int(x) for x in dims],
        "priority": float(weight),
        "digits": float(digits),
        "feature": feature,
    }


if __name__ == "__main__":
    ranking = rank(sys.argv[1:])
    results = here / "results"
    results.mkdir(exist_ok=True)
    assets, config = build(ranking[0]["name"])
    (results / "selection.json").write_text(
        json.dumps({"config": config, "ranking": ranking}, indent=2) + "\n"
    )
    path = root / os.environ["SLURM_ARRAY_JOB_ID"]
    path.mkdir(exist_ok=True)
    torch.save(assets, path / "assets.pt")
    assert (path / "assets.pt").stat().st_size <= 100 * 2**20
    print(ranking[0], config)
