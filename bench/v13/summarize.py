"""Validate a complete delayed run and report aggregate results for pinned v13."""

import hashlib
import math
import os
import sys
from collections import Counter
from pathlib import Path

import analysis
import report
from config import DATA, FILES, HERE, read, save, sha
from metrics import _summary

ROOT = Path(__file__).resolve().parent
MANIFEST = HERE / "results/manifest.json"
BASE, EXACT, JOINT = "v13_r180", "v13_exact", "v13_joint"
PAIRS = ((EXACT, BASE), (JOINT, BASE))
REVISION = "11033b57f74cf15ef73c2ad68400e3e7c40db18f"
BLOBS = {
    "compress.py": "f662345905b8f1cf0ccd74bb15fa3ce897eb60e2",
    "assets.pt": "0202cabe6661ad32040397ba23b7b6997a374418",
}


def check_locks(locks):
    assert {BASE, EXACT} <= locks.keys() <= {BASE, EXACT, JOINT}
    for name, files in locks.items():
        assert files.keys() == BLOBS.keys() and files == read(ROOT / f"{name}.json")
        for file, digest in files.items():
            path = FILES / name / file
            assert sha(path) == digest, path
            if name == BASE:
                # Git computes blob IDs over a length-prefixed byte stream.
                h = hashlib.sha1(f"blob {path.stat().st_size}\0".encode())
                with path.open("rb") as f:
                    hashlib.file_digest(f, lambda: h)
                assert h.hexdigest() == BLOBS[file], path


def load_plan(split):
    assert split in ("dev", "replication")
    manifest = read(MANIFEST)
    for file, digest in manifest["builder"].items():
        assert sha(HERE / file) == digest, file
    spec = manifest["splits"][split]
    path = DATA / split / "plan.json"
    assert sha(path) == spec["sha"]
    records = read(path)
    plan = {r["id"]: r for r in records}
    assert len(records) == len(plan) == spec["n"]
    assert Counter(r["kind"] for r in records) == spec["categories"]
    assert Counter(r["bin"] for r in records) == spec["lengths"]
    return plan, spec["sha"]


def validate(row, spec, rank, names, split):
    key = row["id"]
    assert spec["rank"] == rank and row["mode"] == "delayed", key
    assert all(row[k] == spec[k] for k in ("kind", "bin")), key
    assert names == row["versions"].keys() == row["cost"].keys() == row["tf"].keys()
    assert all(isinstance(row[k], bool) for k in ("equal_kv", "equal_text")), key
    if row["equal_text"]:
        assert row["versions"][BASE] == row["versions"][EXACT], key
    for name in names:
        cost = row["cost"][name]
        report.check_cost(cost, spec["cut"])
        assert cost["visible"] == 288 * spec["cut"], key
        tf = row["tf"][name]
        assert type(tf["n"]) is int and 1 <= tf["n"] <= spec["limit"], key
        assert type(tf["top"]) is int and 0 <= tf["top"] <= tf["n"], key
        assert tf["n"] == row["tf"][BASE]["n"], key
        assert math.isfinite(tf["kl"]) and math.isfinite(tf["dnll"]), key
    if "manual" in row:
        assert split == "dev" and row["manual"].keys() == names | {"bf16", "matched"}
        assert row["manual"]["bf16"]["agreement"] == 1
        for scores in row["manual"].values():
            assert all(scores[k] in (0, 1) for k in ("contains", "exact", "agreement"))
            assert 0 <= scores["f1"] <= 1


def collect(split, job, plan, digest):
    job, *patches = job.split(",")
    replace = {int(r): j for r, j in (p.split(":") for p in patches)}
    assert job.isdigit() and len(replace) == len(patches)
    assert all(0 <= r < 16 and j.isdigit() for r, j in replace.items())
    remaining = dict(plan)
    rows, files = [], []
    for rank in range(16):
        actual = replace.get(rank, job)
        path = DATA / "v13" / actual / f"{rank}.json"
        shard = read(path)
        assert (shard["job"], shard["rank"]) == (actual, rank), path
        assert shard["split"] == split and shard["manifest"] == digest, path
        if rank == 0:
            sources, locks = shard["sources"], shard["locks"]
            check_locks(locks)
            assert {"paired.py", "reference.py"} <= sources.keys()
            for file, h in sources.items():
                assert sha(ROOT / file) == h, file
        assert shard["sources"] == sources and shard["locks"] == locks, path
        for row in shard["rows"]:
            key = row["id"]
            assert key in remaining, ("duplicate or unknown question", key)
            validate(row, remaining.pop(key), rank, locks.keys(), split)
            rows.append(row)
        files.append({"rank": rank, "job": actual, "sha256": sha(path)})
    assert not remaining, ("missing questions", len(remaining))
    assert len({"manual" in r for r in rows}) == 1, "Incomplete manual comparison"
    return rows, files, sources, locks


def manual_scores(rows):
    """Full-prefill and deferred references for the same manual decoder."""
    scores = [r["manual"] for r in rows]
    out = {
        "n": len(rows),
        "denominators": {"bf16": "full prefill", "matched": "delayed question"},
        "agreement_vs_full": {
            name: sum(s[name]["agreement"] for s in scores) / len(rows)
            for name in scores[0]
        },
        "retention_scope": "Perfect answers retained. F1 credit_retention uses shared partial credit.",
    }
    for reference in ("bf16", "matched"):
        by_version = out[reference] = {}
        for name in scores[0]:
            if name == reference:
                continue
            by_metric = by_version[name] = {}
            for key in ("contains", "exact", "f1"):
                before = [s[reference][key] for s in scores]
                after = [s[name][key] for s in scores]
                result = by_metric[key] = _summary(before, after)
                if key == "f1":
                    diff = [b - a for a, b in zip(before, after, strict=True)]
                    result["score_gain"] = math.fsum(d for d in diff if d > 0)
                    result["score_loss"] = math.fsum(d for d in diff if d < 0)
                    total = result["bf16"]
                    result["credit_retention"] = (
                        100 * (total + result["score_loss"]) / total if total else None
                    )
    return out


def fidelity(rows, name):
    """Pool raw teacher-forced sums over all BF16 answer tokens."""
    values = [r["tf"][name] for r in rows]
    n = sum(v["n"] for v in values)
    top = sum(v["top"] for v in values)
    kl = math.fsum(v["kl"] for v in values)
    dnll = math.fsum(v["dnll"] for v in values)
    return {
        "n": n,
        "top": top,
        "top1_pct": 100 * top / n,
        "kl_sum": kl,
        "dnll_sum": dnll,
        "kl_per_token": kl / n,
        "dnll_per_token": dnll / n,
    }


def savings(rows, cost):
    saved = [r["cost"][BASE]["size"] - r["cost"][EXACT]["size"] for r in rows]
    return {
        "candidate": EXACT,
        "reference": BASE,
        "n": len(rows),
        "equal_kv": sum(r["equal_kv"] for r in rows),
        "equal_text": sum(r["equal_text"] for r in rows),
        "saved_bytes": sum(saved),
        "saved_pct": 100 * sum(saved) / cost[BASE]["size"],
        "ratio_gain": cost[EXACT]["ratio"] - cost[BASE]["ratio"],
        "smaller": sum(v > 0 for v in saved),
        "larger": sum(v < 0 for v in saved),
        "min_saved_bytes": min(saved),
        "max_saved_bytes": max(saved),
    }


def main(split, job):
    digest = sha(MANIFEST)
    plan, plan_hash = load_plan(split)
    rows, shards, sources, locks = collect(split, job, plan, digest)
    analysis.PAIRS = PAIRS
    paired = analysis.analyze(rows)
    for field in ("aliases", "mixed"):
        paired["protocol"].pop(field)
    paired["protocol"]["baseline"] = BASE
    result = paired["modes"]["delayed"]
    assert result["n"] == result["answers"] == len(plan)
    cost = {
        name: report.summarize([row["cost"][name] for row in rows]) for name in locks
    }
    output = {
        "split": split,
        "n": len(plan),
        "job": job,
        "report_job": os.getenv("SLURM_JOB_ID"),
        "manifest": digest,
        "plan_sha256": plan_hash,
        "reference": {"name": BASE, "commit": REVISION, "blobs": BLOBS},
        "submission": locks,
        "sources": sources,
        "report_sources": {
            os.path.relpath(path, ROOT): sha(path)
            for path in (
                ROOT / "summarize.py",
                HERE / "analysis.py",
                HERE / "report.py",
                HERE / "metrics.py",
            )
        },
        "shards": shards,
        "cost": cost,
        "timing_scope": "Per-answer stages excluding startup, validation, manual and teacher-forced diagnostics.",
        "exact": savings(rows, cost),
        "analysis": paired,
        "tf": {name: fidelity(rows, name) for name in locks},
    }
    if "manual" in rows[0]:
        output["manual"] = manual_scores(rows)
    save(ROOT / "results" / f"{split}.json", output)
    for name in locks:
        score = result["overall"][name]["exact"]["performance"]
        print(name, "exact", score, "ratio", cost[name]["ratio"], "tf", output["tf"][name])
    print("repack", output["exact"])


if __name__ == "__main__":
    main(*sys.argv[1:])
