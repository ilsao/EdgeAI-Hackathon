"""Verify the frozen split and all scored shards before reporting any comparisons."""

import math
import os
import sys
from collections import Counter

import numpy as np
from analysis import analyze
from config import DATA, HERE, PARTS, locks, read, save, sha
from diagnostics import binary_check, paired_timing, small_panels

MANIFEST = HERE / "results/manifest.json"
STAGES = ("pre", "compress", "dump", "load", "restore", "decode")


def load_plan(split):
    assert split in PARTS
    manifest = read(MANIFEST)
    assert manifest["submission"] == locks(), "Submission hashes changed"
    for path, digest in manifest["builder"].items():
        assert sha(HERE / path) == digest, path
    expected = manifest["splits"][split]
    path = DATA / split / "plan.json"
    assert sha(path) == expected["sha"], "Plan hash changed"
    records = read(path)
    plan = {r["id"]: r for r in records}
    assert len(records) == len(plan) == expected["n"]
    assert Counter(r["kind"] for r in records) == expected["categories"]
    assert Counter(r["bin"] for r in records) == expected["lengths"]
    return manifest, plan


def check_cost(cost, n):
    assert cost["n"] == n and cost["raw"] == 147456 * n
    assert 0 < cost["size"] <= 2 * cost["raw"]
    assert 0 <= cost["visible"] <= 288 * n
    for k in (*STAGES, "encode_peak", "decode_peak"):
        assert math.isfinite(cost[k]) and cost[k] >= 0, k


def collect(job, mode, split, plan, manifest_hash, submissions):
    job, *patches = job.split(",")
    replace = {int(r): other for r, other in (p.split(":") for p in patches)}
    assert len(replace) == len(patches) and all(
        0 <= r < 16 and j.isdigit() for r, j in replace.items()
    )
    assert job.isdigit()
    remaining = dict(plan)
    rows, files = [], []
    sources, names = None, None
    for rank in range(16):
        actual_job = replace.get(rank, job)
        path = DATA / "runs" / actual_job / f"{rank}.json"
        shard = read(path)
        assert (shard["job"], shard["rank"]) == (actual_job, rank), path
        assert (shard["mode"], shard["split"]) == (mode, split), path
        assert shard["manifest"] == manifest_hash, path
        if sources is None:
            sources = shard["sources"]
            assert sources
            for file, digest in sources.items():
                assert sha(HERE / file) == digest, file
        assert shard["sources"] == sources, path
        for row in shard["rows"]:
            key = row["id"]
            assert key in remaining, ("duplicate or unknown question", key)
            spec = remaining.pop(key)
            assert row["mode"] == mode and spec["rank"] == rank, key
            assert (row["kind"], row["bin"]) == (spec["kind"], spec["bin"]), key
            if names is None:
                names = set(row["versions"])
                assert names == submissions.keys()
            assert names == row["versions"].keys() == row["cost"].keys(), key
            n = spec["cut"] if mode == "delayed" else spec["n"]
            for cost in row["cost"].values():
                check_cost(cost, n)
            rows.append(row)
        files.append({"job": actual_job, "rank": rank, "sha256": sha(path)})
    assert not remaining, ("missing questions", len(remaining))
    return rows, files, sources


def summarize(costs):
    raw = sum(c["raw"] for c in costs)
    size = sum(c["size"] for c in costs)
    visible = sum(c["visible"] for c in costs)
    tokens = sum(c["n"] for c in costs)
    elapsed = [math.fsum(c[k] for k in STAGES) for c in costs]
    slowest = max(elapsed)
    worst = costs[elapsed.index(slowest)]
    encode = max(c["encode_peak"] for c in costs)
    decode = max(c["decode_peak"] for c in costs)
    return {
        "n": len(costs),
        "tokens": tokens,
        "raw": raw,
        "size": size,
        "ratio": raw / size,
        "minimum": min(c["raw"] / c["size"] for c in costs),
        "max_size": max(c["size"] for c in costs),
        "visible": visible,
        "masked_packets": sum(c["visible"] < 288 * c["n"] for c in costs),
        "visible_fraction": visible / (288 * tokens),
        "encode_peak": encode,
        "decode_peak": decode,
        "peak_gib": max(encode, decode) / 2**30,
        "total_s": math.fsum(elapsed),
        "mean_time": math.fsum(elapsed) / len(elapsed),
        "p95_time": float(np.percentile(elapsed, 95)),
        "max_time": slowest,
        "margin_s": 60 - slowest,
        "timeouts": sum(t > 60 for t in elapsed),
        "stage_sum_s": {k: math.fsum(c[k] for c in costs) for k in STAGES},
        "stage_max_s": {k: max(c[k] for c in costs) for k in STAGES},
        "slowest_stages_s": {k: worst[k] for k in STAGES},
    }


def main(split, delayed, prompt):
    manifest, plan = load_plan(split)
    digest = sha(MANIFEST)
    jobs = {m: j for m, j in (("delayed", delayed), ("prompt", prompt)) if j != "-"}
    assert jobs, "At least one mode is required"
    rows, shards, sources = [], {}, {}
    for mode, job in jobs.items():
        batch, shards[mode], sources[mode] = collect(
            job, mode, split, plan, digest, manifest["submission"]
        )
        rows.extend(batch)

    assert all(s == next(iter(sources.values())) for s in sources.values())
    analysis = analyze(rows)
    cost = {}
    for mode, result in analysis["modes"].items():
        batch = [r for r in rows if mode == "mixed" or r["mode"] == mode]
        assert result["n"] == len(plan) and result["answers"] == len(batch)
        cost[mode] = {}
        for name in result["versions"]:
            stats = summarize([row["cost"][name] for row in batch])
            cost[mode][name] = stats
            score = result["overall"][name]["exact"]["performance"]
            print(
                mode,
                name,
                "exact",
                score,
                "ratio",
                stats["ratio"],
                "max_s",
                stats["max_time"],
            )

    report = {
        "split": split,
        "n": len(plan),
        "jobs": jobs,
        "report_job": os.getenv("SLURM_JOB_ID"),
        "manifest": digest,
        "plan_sha256": manifest["splits"][split]["sha"],
        "submission": manifest["submission"],
        "sources": sources,
        "report_sources": {
            p: sha(HERE / p)
            for p in ("report.py", "analysis.py", "metrics.py", "diagnostics.py")
        },
        "shards": shards,
        "cost": cost,
        "timing_scope": "Sum of recorded per-answer stages. Excludes model loading and initialization.",
        "analysis": analysis,
        "official_arithmetic": binary_check(),
        "panels_30": small_panels(rows),
        "interaction": paired_timing(rows),
    }
    save(HERE / "results" / f"{split}.json", report)


if __name__ == "__main__":
    main(*sys.argv[1:])
