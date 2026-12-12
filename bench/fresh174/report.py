"""Integrity checks, paired estimates and uncertainty on the frozen examples."""

import json
import sys
from collections import defaultdict

import numpy as np
from settings import HERE, STORE, read, sha, verify

OUT = HERE / "results"
BF, OLD, NEW = MODELS = ("bf16", "final", "balanced174")
REPS = 10000
SEED = 202612122001


def interval(x):
    return np.percentile(x, [2.5, 97.5]).tolist() if len(x) else None


def paired(x):
    return {"estimate": float(x[0]), "ci95": interval(x[1:])}


def samples(rows, keys=MODELS):
    """First row = empirical totals. Other rows use the same draws for all models."""
    rng = np.random.default_rng(SEED)
    strata = defaultdict(dict)
    for r in rows:
        group = strata[r["task"]]
        item = group.setdefault(r["doc"], np.zeros(len(keys) + 1))
        item += [1] + [r[k] for k in keys]
    total = np.zeros((REPS + 1, len(keys) + 1))
    for group in strata.values():
        a = np.array(list(group.values()))
        total[0] += a.sum(0)
        draw = rng.integers(len(a), size=(REPS, len(a)))
        total[1:] += a[draw].sum(1)
    assert total[0, 0] == len(rows)
    return total.T


def stats(rows):
    assert rows
    count, bf, old, new = samples(rows)
    out = {"n": len(rows), "documents": len({r["doc"] for r in rows})}
    valid = bf > 0
    assert valid[0]
    out["valid_ratio_draws"] = int(valid[1:].sum())
    for name, nums in zip(MODELS, (bf, old, new), strict=True):
        info = {
            "sum": float(nums[0]),
            "score_pct": paired(100 * nums / count),
            "all_correct": sum(r[name] == 1 for r in rows),
        }
        if rows[0]["task"] == "quality":
            info["invalid"] = sum(r["invalid"][name] for r in rows)
        if name != BF:
            info["performance"] = paired(100 * nums[valid] / bf[valid])
            info["wins_vs_bf16"] = sum(r[name] > r[BF] for r in rows)
            info["losses_vs_bf16"] = sum(r[name] < r[BF] for r in rows)
        out[name] = info
    out["new_minus_old_score_pp"] = paired(100 * (new - old) / count)
    out["new_minus_old_performance_pp"] = paired(100 * (new - old)[valid] / bf[valid])
    out["wins_vs_old"] = sum(r[NEW] > r[OLD] for r in rows)
    out["losses_vs_old"] = sum(r[NEW] < r[OLD] for r in rows)
    return out


def efficiency(items):
    out = {"packets": len(items), "raw_bytes": sum(x["raw"] for x in items)}

    def times(elapsed):
        return {
            "mean": float(np.mean(elapsed)),
            "p95": float(np.percentile(elapsed, 95)),
            "max": max(elapsed),
        }

    for name in (OLD, NEW):
        compressed = sum(x[name]["size"] for x in items)
        ratios = [x["raw"] / x[name]["size"] for x in items]
        costs = [
            x["pre"] + x[name]["compress"] + x[name]["restore"] + a["decode"]
            for x in items
            for a in x[name]["answers"].values()
        ]
        out[name] = {
            "serialized_bytes": compressed,
            "ratio": out["raw_bytes"] / compressed,
            "minimum": min(ratios),
            "below_174": sum(v < 174 for v in ratios),
            "load_and_restore_s": times([x[name]["restore"] for x in items]),
            "compress_and_save_s": times([x[name]["compress"] for x in items]),
            "full_s": times(costs),
        }
    return out


def boundary(delayed, prompt):
    lookup = {r["id"]: r for r in prompt}
    joined = [
        dict(r, pbf=lookup[r["id"]][BF], pnew=lookup[r["id"]][NEW]) for r in delayed
    ]
    count, bf, new, pbf, pnew = samples(joined, (BF, NEW, "pbf", "pnew"))
    assert min(bf) > 0 and min(pbf) > 0
    return {
        "prompt_minus_delayed_score_pp": paired(100 * (pnew - new) / count),
        "prompt_minus_delayed_bf16_pp": paired(100 * (pbf - bf) / count),
        "prompt_minus_delayed_performance_pp": paired(100 * (pnew / pbf - new / bf)),
    }


def load(plan, run):
    data = (STORE / plan / "plan.json").read_bytes()
    assert data == (OUT / "plan.json").read_bytes()
    digest = sha(data)
    m = json.loads(data)
    assert m["models"] == verify() and m["plan"] == plan
    by_id = {r["id"]: r for r in m["rows"]}
    assert len(by_id) == len(m["rows"]) == 468
    assert (
        len({r["body"] for r in m["rows"]}) == len({r["doc"] for r in m["rows"]}) == 213
    )
    assert len({r["prefix_sha256"] for r in m["rows"]}) == 213
    prior = {
        (r["bucket"], r["index"])
        for version in ("plan.json", "initial/plan.json")
        for r in read(HERE.parent / "ruler/results" / version)["rows"]
    }
    assert all((r["bucket"], r["index"]) not in prior for r in m["rows"])
    expected = {("delayed", key) for key in by_id} | {
        ("prompt", key) for key, r in by_id.items() if not r["bucket"]
    }
    records = []
    packets = defaultdict(list)
    for shard in range(16):
        part = read(STORE / run / f"{shard}.json")
        assert part["plan_sha256"] == digest and part["models"] == m["models"]
        for x in part["items"]:
            mode = x["mode"]
            ids = set(x[BF]["answers"])
            assert all(set(x[k]["answers"]) == ids for k in MODELS)
            for key in sorted(ids):
                expected.remove((mode, key))
                r = by_id[key]
                assert r["shard"] == shard
                assert x["key"] == (key if mode == "prompt" else r["doc"])
                assert x["n"] == r["length" if mode == "prompt" else "cut"]
                assert x["raw"] == x["n"] * 147456
                tag = "ruler" if r["bucket"] else "quality_" + mode
                a = {"doc": r["doc"], "task": r["task"], "id": key, "group": tag}
                for name in MODELS:
                    v = x[name]["answers"][key]["score"]
                    assert 0 <= v <= 1
                    a[name] = v
                if not r["bucket"]:
                    a["hard"] = x["hard"][key]
                    a["invalid"] = {
                        name: x[name]["answers"][key]["invalid"] for name in MODELS
                    }
                records.append(a)
            packets[tag].append(x)
    assert not expected and len(records) == 808
    assert {k: len(v) for k, v in packets.items()} == {
        "quality_delayed": 85,
        "quality_prompt": 340,
        "ruler": 128,
    }
    return m, digest, records, packets


def main():
    plan, run = sys.argv[1:]
    manifest, digest, records, packets = load(plan, run)
    groups = {k: [a for a in records if a["group"] == k] for k in packets}
    results = {}
    for label, group in groups.items():
        results[label] = stats(group)
        results[label]["cost"] = efficiency(packets[label])
        if label.startswith("quality"):
            results[label + "_hard"] = stats([a for a in group if a["hard"]])
    r = groups["ruler"]
    results["ruler_niah"] = stats([a for a in r if a["task"].startswith("niah")])
    results["ruler_other"] = stats([a for a in r if not a["task"].startswith("niah")])
    results["ruler_qa"] = stats([a for a in r if a["task"].startswith("qa_")])
    tasks = {
        task: stats([a for a in r if a["task"] == task])
        for task in sorted({a["task"] for a in r})
    }
    summary = {
        "plan": plan,
        "run": run,
        "plan_sha256": digest,
        "models": manifest["models"],
        "bootstrap": {
            "seed": SEED,
            "replicates": REPS,
            "cluster": "doc",
            "strata": "task",
        },
        "main": results,
        "ruler_by_task": tasks,
        "quality_boundary": boundary(
            groups["quality_delayed"], groups["quality_prompt"]
        ),
        "all_packets": efficiency([x for g in packets.values() for x in g]),
        "peak_allocated_gib_two_codecs": max(
            max(x["encode_peak"], x["decode_peak"]) for g in packets.values() for x in g
        )
        / 2**30,
    }
    for label, y in {**results, **tasks}.items():
        print(
            label,
            y["n"],
            *[round(y[k]["sum"], 4) for k in MODELS],
            *[round(y[k]["performance"]["estimate"], 2) for k in (OLD, NEW)],
            "CI",
            np.round(y[NEW]["performance"]["ci95"], 2),
            "delta",
            np.round(y["new_minus_old_score_pp"]["ci95"], 2),
        )
        if "cost" in y:
            print(y["cost"][NEW])
    print("Boundary", summary["quality_boundary"])
    print("All", summary["all_packets"][NEW])
    (OUT / f"{run}.json").write_text(
        json.dumps(summary, indent=2, allow_nan=False) + "\n"
    )
    audit = {"plan_sha256": digest, "run": run, "scores": records, "packets": packets}
    (OUT / f"{run}-audit.json").write_text(
        json.dumps(audit, separators=(",", ":"), allow_nan=False) + "\n"
    )


if __name__ == "__main__":
    main()
