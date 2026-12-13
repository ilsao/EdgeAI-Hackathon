"""External-order check on paired rows with the same input IDs and BF16 scores."""

import os
from collections import Counter

import analysis
import numpy as np
from config import DATA, HERE, read, save, sha
from metrics import METRICS
from summarize import BASE, EXACT, JOINT, ROOT, check_locks, load_plan

ORDER = [BASE, "fit176", "sentry192", "final"]
OTHERS = ["spectrum197", EXACT, JOINT]
NAMES = ORDER + OTHERS


def indices(report, plan, folder, shards):
    rows = {}
    for rank, item in enumerate(shards):
        assert rank == item["rank"]
        path = DATA / folder / item["job"] / f"{rank}.json"
        assert sha(path) == item["sha256"]
        group = read(path)
        assert group["manifest"] == report["manifest"]
        assert group["split"] == report["split"]
        for r in group["rows"]:
            key = r["id"]
            assert r["mode"] == "delayed" and key not in rows
            assert r["bin"] == plan[key]["bin"] and r["kind"] == plan[key]["kind"]
            assert rank == plan[key]["rank"]
            rows[key] = r
    assert rows.keys() == plan.keys()
    return rows


def paired(split):
    plan, digest = load_plan(split)
    old_path = HERE / "results" / f"{split}.json"
    new_path = ROOT / "results" / f"{split}.json"
    old, new = read(old_path), read(new_path)
    assert new["manifest"] == old["manifest"] == sha(HERE / "results/manifest.json")
    assert new["plan_sha256"] == old["plan_sha256"] == digest
    check_locks(new["submission"])
    left = indices(old, plan, "runs", old["shards"]["delayed"])
    right = indices(new, plan, "v13", new["shards"])
    keys = sorted(plan, key=lambda k: (plan[k]["kind"], k))
    result = {
        "n": len(keys),
        "source_hashes": {"old": sha(old_path), "new": sha(new_path)},
        "bf16_disagreements": sum(left[k]["bf16"] != right[k]["bf16"] for k in keys),
    }
    # Do not silently subset discordant BF16 questions.
    if result["bf16_disagreements"]:
        return result
    groups = [(plan[k]["kind"], plan[k]["bin"]) for k in keys]
    counts = Counter(g[0] for g in groups)
    assert counts == {k: len(keys) * p // 100 for k, p in analysis.TARGET.items()}
    data = []
    for k in keys:
        all_versions = {**left[k]["versions"], **right[k]["versions"]}
        data.append(
            [
                [left[k]["bf16"][m], *(all_versions[v][m] for v in NAMES)]
                for m in METRICS
            ]
        )
    means = analysis._bootstrap(np.array(data), groups)
    analysis.PAIRS = tuple(zip(ORDER, ORDER[1:])) + (
        (BASE, "spectrum197"),
        (JOINT, BASE),
        (EXACT, BASE),
    )
    scenarios = {
        "target": analysis.TARGET,
        "no_retrieval": {k: p for k, p in analysis.TARGET.items() if k != "retrieve"},
        "qa_heavy": analysis.QA,
    }
    out = result["scenarios"] = {}
    for label, weights in scenarios.items():
        scores = sum(w * means[k] for k, w in analysis._weights(weights).items())
        panel = out[label] = {}
        for j, m in enumerate(METRICS):
            x = scores[:, j, :]
            row = analysis._comparison(x, NAMES)
            valid = x[1:, 0] > 0
            above = (x[:, 1:2] > x[:, 2:5] + 1e-12).all(axis=1)
            order = (x[:, 1:4] > x[:, 2:5] + 1e-12).all(axis=1)
            for key, signal in (("v13_first_of_four", above), ("v13_b_c_a", order)):
                row[key] = bool(signal[0]) if x[0, 0] else None
                row["bootstrap_" + key] = (
                    float(signal[1:][valid].mean()) if valid.any() else None
                )
            panel[m] = row
            print(
                split,
                label,
                m,
                row["b_gt_c_gt_a"],
                row["v13_b_c_a"],
                row["bootstrap_v13_b_c_a"],
            )
    return result


if __name__ == "__main__":
    result = {
        "job": os.environ["SLURM_ARRAY_JOB_ID"],
        "mode": "delayed",
        "observed_order": ORDER,
        "bootstrap": {
            "unit": "question",
            "strata": ["kind", "bin"],
            "seed": analysis.SEED,
            "n": analysis.REPS,
        },
        "splits": {s: paired(s) for s in ("dev", "replication")},
    }
    save(ROOT / "results/calibration.json", result)
