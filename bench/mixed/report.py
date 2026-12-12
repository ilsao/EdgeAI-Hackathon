"""Aggregate paired outcomes with no labels, no generated texts and no per-item choices from grading."""

import hashlib
import json
import os
import random
import sys
from collections import Counter

import numpy as np
from simulate import HERE, WORK, read, resample

ARMS = ("control", "static", "online")
MODES = ("delayed", "prompt")


def collect(split, job):
    seed, n = (20261213, 64) if split == "dev" else (8642026, 96)
    old = HERE.parent / "fixed"
    file = old / f"{split}.json"
    assert (
        hashlib.sha256(file.read_bytes()).hexdigest()
        == read(old / "cohorts.json")[split]["sha256"]
    )
    expected = {r["id"]: r for r in random.Random(seed).sample(read(file), n)}
    paths = [WORK / "mixed" / job / f"{i}.json" for i in range(16)]
    rows = [r for p in paths for r in read(p)]
    assert len(rows) == n and set(expected) == {r["id"] for r in rows}
    for r in rows:
        ref = expected[r["id"]]
        assert r["task"] == ref["task"] and r["suffix"] == ref["length"] - ref["cut"]
        for mode in MODES:
            m = r[mode]
            assert m["raw"] == 147456 * ref["cut" if mode == "delayed" else "length"]
            assert m["sizes"]["static"] == m["sizes"]["online"]
    return rows, [hashlib.sha256(p.read_bytes()).hexdigest() for p in paths]


def stats(rows):
    out = {
        "n": len(rows),
        "tail_active": sum(r["width"] > 0 for r in rows),
        "alpha": dict(Counter(str(r["multiplier"] * 2.5) for r in rows)),
        "ref_checked": sum("ref_match" in r for r in rows),
        "ref_mismatches": sum(not r.get("ref_match", True) for r in rows),
        "width_min_median_max": np.percentile(
            [r["width"] for r in rows], [0, 50, 100]
        ).tolist(),
        "peak_GiB": max(r["peak"] for r in rows) / 2**30,
    }
    for k in ("search_seconds", "tail_seconds", "common"):
        out[k] = float(np.mean([r[k] for r in rows]))
    idx = np.random.default_rng(18338).integers(len(rows), size=(20000, len(rows)))
    for arm in ARMS:

        def seconds(r, arm=arm):
            return (
                r["common"]
                + r["dump"]
                + r["decode"][arm]
                + (r["tail_seconds"] if arm != "control" else 0)
                + (r["search_seconds"] if arm == "online" else 0)
            )

        times = [seconds(r) for r in rows]
        out[arm] = {
            "ratio": sum(r["raw"] for r in rows) / sum(r["sizes"][arm] for r in rows),
            "min_ratio": min(r["raw"] / r["sizes"][arm] for r in rows),
            "mean_seconds": float(np.mean(times)),
            "max_seconds": max(times),
            "over_60": sum(t > 60 for t in times),
        }
    for metric in ("lb", "contains", "exact"):

        def values(arm, metric=metric):
            return np.array([r["scores"][arm][metric] for r in rows])

        base = values("base")
        for arm in ARMS:
            scores = values(arm)
            out[arm][metric] = {
                "base": float(base.sum()),
                "pred": float(scores.sum()),
                "performance": float(100 * scores.sum() / base.sum())
                if base.sum()
                else None,
            }
        for a, b in (
            ("static", "control"),
            ("online", "static"),
            ("online", "control"),
        ):
            key = a + "_minus_" + b
            delta = values(a) - values(b)
            totals = base[idx].sum(1)
            ok = totals > 0
            pp = 100 * delta[idx].sum(1)[ok] / totals[ok]
            out.setdefault(key, {})[metric] = {
                "pp": float(100 * delta.sum() / base.sum()) if base.sum() else None,
                "interval": np.percentile(pp, [2.5, 97.5]).tolist()
                if ok.any()
                else None,
                "better": int((delta > 0).sum()),
                "worse": int((delta < 0).sum()),
                "same": int((delta == 0).sum()),
            }
    if all("middle" in r["scores"] for r in rows):
        base = np.array([r["scores"]["base"]["lb"] for r in rows])
        middle = np.array([r["scores"]["middle"]["lb"] for r in rows])
        static = np.array([r["scores"]["static"]["lb"] for r in rows])
        diff = static - middle
        totals = base[idx].sum(axis=1)
        ok = totals > 0
        out["middle"] = {
            "base": float(base.sum()),
            "pred": float(middle.sum()),
            "performance": float(100 * middle.sum() / base.sum())
            if base.sum()
            else None,
            "same_bytes": all(
                r["sizes"]["middle"] == r["sizes"]["static"] for r in rows
            ),
            "tail_minus_middle_pp": float(100 * diff.sum() / base.sum())
            if base.sum()
            else None,
            "interval": np.percentile(
                100 * diff[idx].sum(1)[ok] / totals[ok], [2.5, 97.5]
            ).tolist()
            if ok.any()
            else None,
        }
    return out


def main():
    split, job = sys.argv[1:]
    rows, hashes = collect(split, job)
    out = {
        "job": job,
        "report_job": os.environ["SLURM_ARRAY_JOB_ID"],
        "hashes": hashes,
        "lock": read(HERE / "results/lock.json"),
    }
    for mode in MODES:
        out[mode] = stats([r[mode] for r in rows])
    for label, test in [("within", True), ("beyond", False)]:
        group = [
            r["prompt"]
            for r in rows
            if ((r["prompt"]["width"] + 4 >= r["suffix"]) == test)
        ]
        if group:
            out["suffix_" + label] = stats(group)
    out["mixture"] = {}
    for arm in ARMS:
        data = [
            {
                mode: {
                    "base": r[mode]["scores"]["base"]["lb"],
                    "pred": r[mode]["scores"][arm]["lb"],
                    "raw": r[mode]["raw"],
                    "size": r[mode]["sizes"][arm],
                }
                for mode in MODES
            }
            for r in rows
        ]
        out["mixture"][arm] = resample(data, MODES)
    target = HERE / "results" / f"{split}.json"
    target.write_text(json.dumps(out, indent=2, allow_nan=False) + "\n")
    print(target, hashlib.sha256(target.read_bytes()).hexdigest())
    for mode in MODES:
        print(
            mode,
            [out[mode][a]["lb"]["performance"] for a in ARMS],
            out[mode]["ref_mismatches"],
        )


if __name__ == "__main__":
    main()
