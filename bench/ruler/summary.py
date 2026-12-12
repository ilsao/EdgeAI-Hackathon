"""Aggregate all frozen pairs once, including zeros and partial matches."""

import json
import math
import statistics
import sys
from collections import Counter
from pathlib import Path

import numpy as np
from protocol import HERE, LOCK, REV, SOURCE, STORE, sha, verify_codec

RESULTS = HERE / "results"
CATEGORY = {
    "niah": "retrieval",
    "vt": "tracing",
    "qa": "qa",
    "cwe": "aggregation",
    "fwe": "aggregation",
}


def stats(rows):
    n = len(rows)
    base, pred, raw, size = (
        math.fsum(r[k] for r in rows) for k in ("base", "pred", "raw", "size")
    )
    return {
        "n": n,
        "base": base,
        "pred": pred,
        "bf16_pct": base * 100 / n,
        "compressed_pct": pred * 100 / n,
        "performance": 100 * pred / base if base else None,
        "ratio": raw / size,
        "raw": int(raw),
        "size": int(size),
        "wins": sum(r["pred"] > r["base"] for r in rows),
        "ties": sum(r["pred"] == r["base"] for r in rows),
        "losses": sum(r["pred"] < r["base"] for r in rows),
    }


def grouped(rows, key):
    return {
        name: stats([r for r in rows if key(r) == name])
        for name in sorted({key(r) for r in rows})
    }


def paired_ci(rows):
    # Sample whole pairs independently within each task, keeping task sizes fixed.
    trials, seed = 10000, 20261212
    rand = np.random.default_rng(seed)
    pairs = np.zeros((trials, 2))
    for task in sorted({r["task"] for r in rows}):
        values = np.array([[r["base"], r["pred"]] for r in rows if r["task"] == task])
        pairs += values[rand.integers(len(values), size=(trials, len(values)))].sum(
            axis=1
        )
    assert np.all(pairs[:, 0] > 0)
    return {
        "trials": trials,
        "seed": seed,
        "performance_95": np.percentile(
            100 * pairs[:, 1] / pairs[:, 0], [2.5, 97.5]
        ).tolist(),
        "difference_pp_95": np.percentile(
            100 * (pairs[:, 1] - pairs[:, 0]) / len(rows), [2.5, 97.5]
        ).tolist(),
    }


def summarize(rows):
    assert (
        len({r["id"] for r in rows})
        == len({r["prefix_sha256"] for r in rows})
        == len(rows)
        == 128
    )
    assert sorted(Counter(r["task"] for r in rows).values()) == [9] * 2 + [10] * 11
    for r in rows:
        assert 0 <= r["base"] <= 1 and 0 <= r["pred"] <= 1
        assert 4096 <= r["cut"] < r["length"] <= 16384
        assert r["raw"] == r["cut"] * 147456 and 0 < r["size"] <= 2 * r["raw"]
        assert r["seconds"] == r["enc"] + r["restore"] + r["decode"]
    tasks = grouped(rows, lambda r: r["task"])
    macro = {
        field: statistics.mean(round(t[field], 2) for t in tasks.values())
        for field in ("bf16_pct", "compressed_pct")
    }
    timings = {
        f"{k}_mean": statistics.mean(r[k] for r in rows)
        for k in ("enc", "restore", "decode", "seconds")
    }
    return {
        "pooled": stats(rows),
        "macro": macro,
        "paired_task_bootstrap": paired_ci(rows),
        "cut_range": [min(r["cut"] for r in rows), max(r["cut"] for r in rows)],
        "prompt_range": [
            min(r["length"] for r in rows),
            max(r["length"] for r in rows),
        ],
        "ratio_min": min(r["raw"] / r["size"] for r in rows),
        "timing": {
            **timings,
            "seconds_max": max(r["seconds"] for r in rows),
            "over_60": sum(r["seconds"] > 60 for r in rows),
            "peak_GiB": max(r["peak"] for r in rows) / 2**30,
        },
        "by_task": tasks,
        "by_category": grouped(rows, lambda r: CATEGORY[r["task"].split("_")[0]]),
        "by_source": grouped(rows, lambda r: str(r["bucket"])),
        "by_qwen_prefix": grouped(
            rows,
            lambda r: (
                "4k-8k"
                if r["cut"] < 8192
                else ("8k-12k" if r["cut"] < 12288 else "12k-16k")
            ),
        ),
    }


def main():
    verify_codec()
    job = sys.argv[1]
    data = (RESULTS / "plan.json").read_bytes()
    manifest = json.loads(data)
    assert manifest["lock"] == LOCK and manifest["revision"] == REV
    assert manifest["source"] == {str(k): v for k, v in SOURCE.items()}
    rows = manifest["rows"]
    if sys.argv[2:] == ["--changed"]:
        from merge import merge

        merge(job, manifest, sha(data))
    for shard in range(0 if sys.argv[2:] == ["--changed"] else 16):
        src = json.loads((STORE / job / f"{shard}.json").read_text())
        assert src["plan_sha256"] == sha(data)
        assigned = [r for r in rows if r["shard"] == shard]
        assert len(assigned) == 8
        for r, stats_row in zip(assigned, src["rows"], strict=True):
            assert stats_row["id"] == r["id"] and stats_row.keys() & r.keys() == {"id"}
            r.update(stats_row)
    summary = {"job": job, "plan_sha256": sha(data), "lock": LOCK, **summarize(rows)}
    for name, value in (("summary", summary), ("rows", rows)):
        target = RESULTS / f"{name}.json"
        if target.exists() and json.loads(target.read_text()) != value:
            target = Path(STORE / job / f"{name}.json")
        target.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")
        print(target, sha(target.read_bytes()))
    print(json.dumps(summary["pooled"]))


if __name__ == "__main__":
    main()
