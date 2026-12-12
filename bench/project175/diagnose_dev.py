"""Exploratory paired differences on development panels, clustered by prefix."""

import json
import os
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent


def main(job):
    data = Path(os.environ["KV_WORK"]) / "project175" / job
    rows = [json.loads((data / f"{i}.json").read_bytes()) for i in range(16)]
    dev = json.loads((HERE / "results" / (job + ".json")).read_bytes())
    assert dev["race"] == 1200 and dev["dev"] == 240
    winner = dev["best"]
    rng = np.random.default_rng(4932)
    result = {"job": job, "selected": winner, "control": "route175"}
    for name, idx in [("RACE", 0), ("LongBench", 1)]:
        for view, start in [("all", 0), ("after_pilot", 5)]:
            rows0 = [r for shard in rows for r in shard[idx][start:]]
            a, b = [np.array([x[k] for x in rows0]) for k in [winner, "route175"]]
            delta = a - b
            if idx == 0:
                delta = delta.mean(1)
            rep = delta[rng.integers(len(delta), size=(10000, len(delta)))].mean(axis=1)
            interval = np.quantile(rep, [0.025, 0.975], axis=0)
            labels = (
                ["first_kl", "first_top1", "accuracy", "invalid"]
                if idx == 0
                else ["kl", "first_kl", "top1", "first_top1"]
            )
            metrics = {
                k: {"diff": float(v), "lo": float(lo), "hi": float(hi)}
                for k, v, lo, hi in zip(labels, delta.mean(0), *interval)
            }
            record = {"prefixes": len(delta), "metrics": metrics}
            if idx == 0:
                record["answers_gained"] = int((a[:, :, 2] > b[:, :, 2]).sum())
                record["answers_lost"] = int((a[:, :, 2] < b[:, :, 2]).sum())
            result[name + "_" + view] = record
            print(name, view, record)
    (HERE / "results/dev_deltas.json").write_text(json.dumps(result, indent=2) + "\n")


if __name__ == "__main__":
    main(sys.argv[1])
