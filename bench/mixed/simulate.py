"""Sensitivity analysis with paired local outcomes. No inference about the actual OJ mix."""

import json
import os
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
WORK = Path(os.environ["KV_WORK"])
RANDOM = 864120
N = 50000


def read(path):
    return json.loads(path.read_text())


def resample(rows, arms, metric=""):
    rng = np.random.default_rng(RANDOM)
    # Keep a fixed panel of uniformly ordered distinct IDs for all mixture scenarios.
    ix = np.stack([rng.choice(len(rows), size=30, replace=False) for _ in range(N)])
    vals = np.array(
        [
            [
                [r[a][key] for key in ["base" + metric, "pred" + metric, "raw", "size"]]
                for r in rows
            ]
            for a in arms
        ],
        dtype=float,
    )
    out = []
    for n in [0, 1, 3, 6, 9, 12, 15, 18, 21, 24, 27, 30]:
        sums = vals[1, ix[:, :n]].sum(axis=1) + vals[0, ix[:, n:]].sum(axis=1)
        ok = sums[:, 0] > 0
        p = 100 * sums[ok, 1] / sums[ok, 0]
        cr = sums[:, 2] / sums[:, 3]
        pooled = (1 - n / 30) * vals[0].sum(axis=0) + (n / 30) * vals[1].sum(axis=0)
        out.append(
            {
                "prompt_n": n,
                "pool": 100 * pooled[1] / pooled[0],
                "p025_median_p975": np.percentile(p, [2.5, 50, 97.5]).tolist(),
                "ratio_025_median_975": np.percentile(cr, [2.5, 50, 97.5]).tolist(),
                "share_le_88_67": float((p <= 88.67).mean()),
                "share_lt_95": float((p < 95).mean()),
                "undefined": int((~ok).sum()),
            }
        )
    return out


def main():
    old = read(HERE.parent / "oj864/results/diagnostic.json")["paired"]
    rows = [
        r for i in range(16) for r in read(WORK / "oj864" / old["job"] / f"{i}.json")
    ]
    assert len(rows) == len({r["id"] for r in rows}) == 96
    for mode in ["delayed", "prompt"]:
        for key in ("base", "pred"):
            assert (
                abs(sum(r[mode][key] for r in rows) - old[mode]["longbench"][key])
                < 1e-8
            )
    result = {
        "job": os.environ["SLURM_ARRAY_JOB_ID"],
        "seed": RANDOM,
        "draws": N,
        "source": old["job"],
        "longbench": resample(rows, ("delayed", "prompt")),
        "contains": resample(rows, ("delayed", "prompt"), "_contains"),
        "exact": resample(rows, ("delayed", "prompt"), "_exact"),
    }
    (HERE / "results/mix.json").write_text(json.dumps(result, indent=2) + "\n")
    print("paired", len(rows), "draws", N)


if __name__ == "__main__":
    main()
