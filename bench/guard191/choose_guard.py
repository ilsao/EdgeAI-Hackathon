"""Rank guard choices by dev scores only and expose uncertainty."""

import json
import sys
from pathlib import Path

import numpy as np
from transfer_dev import loc

HERE = Path(__file__).resolve().parent


def main(job):
    table = json.loads((HERE / "results/development.json").read_bytes())
    assert table["job"] == job
    arms = table["arms"]
    weight = np.array([0.25, 0.50, 0.25])
    race_min = min(arms[k]["correct"] for k in ("wide", "exact"))
    loss = {}
    for k, a in arms.items():
        cost = float(weight @ a["below95"])
        loss[k] = {
            "risk": cost,
            "qualified": bool(
                a["ratio"] >= 185 and a["correct"] >= race_min and min(a["perf"]) >= 95
            ),
            "cost": cost + 0.4 * (1 - a["correct"] / 1200),
        }
    best = min((k for k in ("wide", "exact")), key=lambda k: loss[k]["cost"])
    eligible = [
        k
        for k in loss
        if loss[k]["qualified"]
        and loss[k]["cost"] < loss[best]["cost"]
        and k not in ("wide", "exact")
    ]
    new = min(eligible, key=lambda k: loss[k]["cost"]) if eligible else None
    r = {"job": job, "reference": best, "new": new, "arms": loss}
    raw = [
        x
        for i in range(16)
        for x in json.loads(loc(job, i).read_bytes())
        if x["tag"] == "delayed"
    ]
    assert len(raw) == 240
    y = np.array([x["metrics"]["bf16"] for x in raw])
    idx = np.random.default_rng(82311).integers(0, 240, size=(10000, 240))
    den = y[idx].sum(1)
    ref = np.array([x["metrics"][best] for x in raw])
    for k, a in loss.items():
        delta = np.array([x["metrics"][k] for x in raw]) - ref
        effect = 100 * delta[idx].sum(1) / den
        a["ci95_vs_reference"] = np.quantile(effect, [0.025, 0.975], axis=0).T.tolist()
    print(r)
    (HERE / "decision.json").write_text(json.dumps(r, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main(sys.argv[1])
