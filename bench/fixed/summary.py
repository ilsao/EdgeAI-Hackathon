"""Report pooled performance only. No model output, label or item-level analysis."""

import collections
import hashlib
import json
import os
import random
import sys
from pathlib import Path

here = Path(__file__).resolve().parent
root = Path(os.environ["KV_WORK"]) / "fixed"


def rows(job):
    return [
        r for i in range(16) for r in json.loads((root / job / f"{i}.json").read_text())
    ]


def check(samples, split):
    path = here / f"{split}.json"
    expected = json.loads((here / "cohorts.json").read_text())[split]
    assert hashlib.sha256(path.read_bytes()).hexdigest() == expected["sha256"]
    keys = (
        "id",
        "context_sha256",
        "prefix_hash",
        "suffix_hash",
        "cut",
        "length",
        "task",
        "limit",
    )
    assert len(samples) == expected["n"]
    assert {tuple(r[k] for k in keys) for r in samples} == {
        tuple(r[k] for k in keys) for r in json.loads(path.read_text())
    }
    assert all(
        r["raw"] == 147456 * r["cut"] and 4096 <= r["cut"] < r["length"] <= 16384
        for r in samples
    )


def report(samples):
    groups = collections.defaultdict(list)
    for r in samples:
        assert 0 < r["size"] <= 2 * r["raw"]
        groups[r["task"]].append((r["base"], r["pred"]))
    d = {k: sum(r[k] for r in samples) for k in ("base", "pred", "raw", "size")}
    d["n"] = len(samples)
    d["ratio"] = d["raw"] / d["size"]
    d["performance"] = 100 * d["pred"] / d["base"]
    d["min_ratio"] = min(r["raw"] / r["size"] for r in samples)
    d["seconds_max"] = max(r["seconds"] for r in samples)
    d["seconds_mean"] = sum(r["seconds"] for r in samples) / d["n"]
    d["peak_GiB"] = max(r["peak"] for r in samples) / 2**30
    d["over_time"] = sum(r["seconds"] > 60 for r in samples)
    rng = random.Random(745398)
    values = []
    for _ in range(10000):
        a, b = zip(
            *(r for g in groups.values() for r in rng.choices(g, k=len(g))), strict=True
        )
        values.append(100 * sum(b) / sum(a))
    values.sort()
    d["bootstrap_95"] = [values[250], values[9749]]
    return d


def main():
    split, job, label = sys.argv[1:4]
    samples = rows(job)
    check(samples, split)
    baseline = (
        rows("1019141")
        if split == "dev"
        else json.loads((here.parent / "blend/results/holdout.json").read_text())[
            "rows"
        ]
    )
    bases = {r["id"]: r["base"] for r in baseline}
    delta = sum(r["base"] != bases[r["id"]] for r in samples)
    d = {"job": job, "label": label, "set": split, "baseline_mismatches": delta}
    if "variants" in samples[0]:
        for key in samples[0]["variants"]:
            d[key] = report([{**r, **r["variants"][key]} for r in samples])
    else:
        d["overall"] = report(samples)
    print(json.dumps(d, indent=2))
    (here / "results" / f"{split}-{job}.json").write_text(
        json.dumps(d, indent=2) + "\n"
    )


if __name__ == "__main__":
    main()
