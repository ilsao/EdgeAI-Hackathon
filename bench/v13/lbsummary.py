"""Audit every ID, decoder and archive before summarizing the LongBench diagnostic."""

import os
import sys
from collections import Counter

import numpy as np
from config import DATA, read, save, sha
from lbplan import HERE, MANIFEST
from metrics import _summary
from report import check_cost, summarize
from summarize import BASE, EXACT, JOINT, check_locks

NAMES = (BASE, EXACT, JOINT)
METRICS = ("lb", "contains", "exact", "f1")


def collect(spec):
    plan = read(MANIFEST)
    assert all(sha(HERE / p) == h for p, h in plan["source"].items())
    left = {row["id"]: row for row in plan["rows"]}
    assert len(left) == plan["n"]
    source = sha(HERE / "lb_run.py")
    job, *patches = spec.split(",")
    retries = {int(k): v for k, v in (x.split(":") for x in patches)}
    assert len(retries) == len(patches) and all(0 <= i < 16 for i in retries)
    files = []
    rows = []
    for rank in range(16):
        actual = retries.get(rank, job)
        assert actual.isdigit()
        path = DATA / "v13-lb-runs" / actual / f"{rank}.json"
        shard = read(path)
        assert (actual, rank) == (shard["job"], shard["rank"])
        assert shard["source"] == source and shard["plan"] == sha(MANIFEST)
        if not rank:
            locks = shard["locks"]
            check_locks(locks)
        assert shard["locks"] == locks
        for r in shard["rows"]:
            expected = left.pop(r["id"])
            assert (rank, r["task"]) == (expected["rank"], expected["task"])
            assert r["scores"].keys() == {*NAMES, "full", "matched"}
            for name in NAMES:
                check_cost(r["cost"][name], expected["cut"])
            for scores in r["scores"].values():
                assert all(0 <= scores[k] <= 1 for k in METRICS)
            if r["equal_text"]:
                assert r["scores"][BASE] == r["scores"][EXACT]
            rows.append(r)
        files.append({"job": actual, "rank": rank, "sha256": sha(path)})
    assert not left
    return sorted(rows, key=lambda x: x["id"]), files, locks


def stats(rows):
    out = {}
    for ref in ("full", "matched"):
        out[ref] = {}
        for name in (*NAMES, "matched" if ref == "full" else "full"):
            values = {
                "agreement": sum(r["scores"][name]["same_" + ref] for r in rows)
                / len(rows)
            }
            for m in METRICS:
                bf = [r["scores"][ref][m] for r in rows]
                x = [r["scores"][name][m] for r in rows]
                values[m] = _summary(bf, x)
            out[ref][name] = values
    return out


def intervals(rows):
    # Same stratified bootstrap draw for all versions and both BF16 paths.
    rng = np.random.default_rng(20261213)
    names = ("full", "matched", *NAMES)
    samples = np.zeros((5000, len(names)))
    for task, n in sorted(Counter(r["task"] for r in rows).items()):
        x = np.array(
            [
                [r["scores"][name]["lb"] for name in names]
                for r in rows
                if r["task"] == task
            ]
        )
        samples += rng.multinomial(n, np.full(n, 1 / n), size=5000) @ x
    out = {}
    for col, ref in enumerate(names[:2]):
        ok = samples[:, col] > 0
        scores = 100 * samples[ok, 2:] / samples[ok, col, None]
        out[ref] = {
            name: {
                "performance": np.percentile(scores[:, i], [2.5, 97.5]).tolist(),
                "vs_v13_pp": np.percentile(
                    scores[:, i] - scores[:, 0], [2.5, 97.5]
                ).tolist(),
            }
            for i, name in enumerate(NAMES)
        }
    return out


def main(spec):
    rows, files, locks = collect(spec)
    tasks = sorted({r["task"] for r in rows})
    details = {task: stats([r for r in rows if r["task"] == task]) for task in tasks}
    summary = stats(rows)
    sensitivity = {}
    for task in tasks:
        keep = [r for r in rows if r["task"] != task]
        totals = stats(keep)
        sensitivity[task] = {
            "remaining": len(keep),
            **{
                ref: {v: totals[ref][v]["lb"]["performance"] for v in NAMES}
                for ref in ("full", "matched")
            },
        }
    print("without trec", sensitivity.get("trec"))
    costs = {name: summarize([row["cost"][name] for row in rows]) for name in NAMES}
    for v in NAMES:
        print(
            v,
            costs[v]["ratio"],
            "full",
            summary["full"][v]["lb"]["performance"],
            "matched",
            summary["matched"][v]["lb"]["performance"],
            "max",
            costs[v]["max_time"],
        )
    result = dict(
        job=spec,
        report_job=os.environ["SLURM_ARRAY_JOB_ID"],
        n=len(rows),
        shards=files,
        source=sha(HERE / "lb_run.py"),
        plan=sha(MANIFEST),
        submission=locks,
        overall=summary,
        by_task=details,
        leave_one_task_out=sensitivity,
        summary_source=sha(HERE / "lbsummary.py"),
        smaller=sum(r["cost"][EXACT]["size"] < r["cost"][BASE]["size"] for r in rows),
        equal_kv=sum(r["equal_kv"] for r in rows),
        equal_text=sum(r["equal_text"] for r in rows),
        lb_ci95=intervals(rows),
        cost=costs,
    )
    print("equal", result["equal_kv"], result["equal_text"])
    save(HERE / "results/lb.json", result)


if __name__ == "__main__":
    main(sys.argv[1])
