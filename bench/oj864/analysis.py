"""Paired, finite-population simulations and a scoring/continuation sensitivity check."""

import hashlib
import json
import math
import os
import random
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
WORK = Path(os.environ["KV_WORK"])
FIXED = HERE.parent / "fixed"
SEED = 8642026
SCORE = 88.67


def read(p):
    return json.loads(p.read_bytes())


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def scores(rows, metric=""):
    valid = [r for r in rows if "base" + metric in r]
    base, pred = [
        np.array([r[k + metric] for r in valid], dtype=float) for k in ("base", "pred")
    ]
    b, p = map(math.fsum, (base, pred))
    return {
        "n": len(valid),
        "base": b,
        "pred": p,
        "net_loss": b - p,
        "performance": 100 * p / b if b else None,
        "wins": int((pred > base).sum()),
        "ties": int((pred == base).sum()),
        "losses": int((pred < base).sum()),
        "big_drop_ge_half": int((base - pred >= 0.5).sum()),
        "one_to_zero": int(((base == 1) & (pred == 0)).sum()),
        "zero_to_one": int(((base == 0) & (pred == 1)).sum()),
        "ratio": sum(r["raw"] for r in valid) / sum(r["size"] for r in valid)
        if valid
        else None,
    }


def grouped(rows, key):
    return {
        label: scores([r for r in rows if key(r) == label])
        for label in sorted({key(r) for r in rows})
    }


def simulate(rows):
    # Without replacement within a set. Keep all baseline/codec scores paired.
    rng = random.Random(SEED)
    trials = 100_000
    ix = np.array([rng.sample(range(len(rows)), 30) for _ in range(trials)])
    base, pred = (
        np.array([r[k] for r in rows])[ix].sum(axis=1) for k in ("base", "pred")
    )
    valid = base > 0
    ratios = 100 * pred[valid] / base[valid]
    return {
        "draws": trials,
        "count": 30,
        "seed": SEED,
        "undefined": int((~valid).sum()),
        "median_baseline_total": float(np.median(base)),
        "performance_percentiles_2.5_50_97.5": np.percentile(
            ratios, [2.5, 50, 97.5]
        ).tolist(),
        "share_at_or_below_88.67": float(np.mean(ratios <= SCORE)),
        "share_below_95": float(np.mean(ratios < 95)),
        "mean_30_baseline_total": float(base.mean()),
    }


def original():
    release = read(FIXED / "results/final.json")
    path = FIXED / "validation.json"
    assert digest(path) == release["cohorts"]["validation"]["sha256"]
    assert all(
        digest(HERE.parents[1] / "highrate/submissions/final" / name) == lock
        for name, lock in release["sha256"].items()
    )
    d = WORK / "fixed" / release["validation_job"]
    files = [d / f"{i}.json" for i in range(16)]
    expected = read(FIXED / "results/independent.json")["validation"][
        "shard_hashes_sha256"
    ]
    assert (
        hashlib.sha256("".join(digest(p) for p in files).encode()).hexdigest()
        == expected
    )
    by_id = {r["id"]: r for path0 in files for r in read(path0)}
    manifest = read(path)
    rows = [by_id[r["id"]] for r in manifest]
    assert len(rows) == len(by_id) == 640 and all(
        r.items() <= v.items() for r, v in zip(manifest, rows, strict=True)
    )
    assert math.isclose(
        scores(rows)["performance"], release["validation"]["performance"]
    )
    return rows


def paired(rows, job):
    folder = WORK / "oj864" / job
    data = [r for i in range(16) for r in read(folder / f"{i}.json")]
    prev = {r["id"]: r for r in random.Random(SEED).sample(rows, 96)}
    assert len(data) == 96 and {r["id"] for r in data} == prev.keys()
    out = {"job": job, "seed": SEED}
    for mode in ["delayed", "prompt"]:
        arm = [r[mode] for r in data]
        out[mode] = {
            "longbench": scores(arm),
            "casefold_exact": scores(arm, "_exact"),
            "casefold_contains": scores(arm, "_contains"),
            "equal_decoded_text": sum(r["token_text_equal"] for r in arm),
        }
        out[mode]["by_family"] = {
            g: scores([r[mode] for r in data if family(r) == g])
            for g in sorted(set(map(family, data)))
        }
    for k in ["base", "pred", "size"]:
        out[f"replay_mismatch_{k}"] = sum(
            r["delayed"][k] != prev[r["id"]][k] for r in data
        )
    out["base_score_changed_across_modes"] = sum(
        r["prompt"]["base"] != r["delayed"]["base"] for r in data
    )
    # Compare both timing modes under a common paired bootstrap draw.
    rng = np.random.default_rng(SEED)
    idx = rng.integers(len(data), size=(20000, len(data)))

    def bootstrap(mode):
        a, b = (
            np.array([r[mode][k] for r in data])[idx].sum(axis=1)
            for k in ["base", "pred"]
        )
        return b / a * 100

    delta = bootstrap("prompt") - bootstrap("delayed")
    out["prompt_minus_delayed_pp_95"] = np.percentile(delta, [2.5, 97.5]).tolist()
    return out


def family(r):
    t = r["task"]
    if t.startswith("passage_retrieval"):
        return "retrieval"
    if t in ("hotpotqa", "2wikimqa", "triviaqa"):
        return "short_qa"
    if t in ("lsht", "trec"):
        return "classification"
    if t == "repobench-p":
        return "code"
    if t in ("samsum", "gov_report", "vcsum"):
        return "summary"
    assert t == "dureader"
    return t


def main():
    rows = original()
    report = {
        "job": os.environ["SLURM_ARRAY_JOB_ID"],
        "submission": 864,
        "validation": scores(rows),
        "by_task": grouped(rows, lambda r: r["task"]),
        "by_family": grouped(rows, family),
        "non_retrieval": scores([r for r in rows if family(r) != "retrieval"]),
        "by_prefix": grouped(rows, lambda r: f"{r['cut'] // 4096 * 4}k"),
        "by_limit": grouped(rows, lambda r: r["limit"]),
        "draw_30": simulate(rows),
    }
    if len(sys.argv) > 1:
        report["paired"] = paired(rows, sys.argv[1])
    target = (
        HERE
        / "results"
        / ("diagnostic.json" if "paired" in report else "validation.json")
    )
    target.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    print(target, digest(target))


if __name__ == "__main__":
    main()
