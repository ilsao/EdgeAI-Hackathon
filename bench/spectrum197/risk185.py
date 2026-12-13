"""Score-only sensitivity analysis. Do not use as an estimate of the hidden judge distribution."""

import json
import os
from pathlib import Path

import numpy as np
from compare185 import load

HERE = Path(__file__).resolve().parent


def read(p):
    return json.loads((HERE / "results" / p).read_bytes())


def summarize():
    audit = read("audit.json")
    ref = load("1023915")
    cand = load(audit["longbench"])
    assert set(ref) == set(cand) and len(ref) == 1280
    ext = read(audit["validation"] + ".json")
    long = read("long-" + audit["longbench"] + ".json")
    assert long["hashes"] == audit["checksums"]
    external = ext["all"]
    raw = external["raw"] + sum(long[m]["raw"] for m in ("delayed", "prompt"))
    size = external["size"] + sum(
        long[m]["arms"]["test"]["size"] for m in ("delayed", "prompt")
    )
    assert 2 * raw >= size
    old = json.loads((HERE.parent / "fit176/results/audit.json").read_bytes())
    improvement = {
        m: audit[m]["performance"] - old[m]["performance"]
        for m in (
            "quality_delayed",
            "quality_prompt",
            "ruler",
            "longbench_delayed",
            "longbench_prompt",
        )
    }
    scores = {
        "job": os.environ["SLURM_ARRAY_JOB_ID"],
        "source": audit["longbench"],
        "packets": external["packets"] + len(cand),
        "ratio": raw / size,
        "raw": raw,
        "size": size,
        "minimum": min(audit[k]["minimum"] for k in improvement),
        "difference_pp": improvement,
        "all_higher": all(v > 0 for v in improvement.values()),
        "timings": {m: long[m]["arms"]["test"]["total"] for m in ("delayed", "prompt")},
        "external_total_s": external["total_s"],
    }
    assert scores["packets"] == 1833 and scores["minimum"] >= 0.5
    ids = sorted(k for k, m in cand if m == "prompt")
    rng = np.random.default_rng(176604)
    n = 20000
    # Paired, uniformly sampled distinct documents, random membership order within each draw.
    index = rng.random((n, len(ids)), dtype=np.float32).argpartition(29, axis=1)[:, :30]
    order = rng.random((n, 30), dtype=np.float32).argsort(axis=1)
    scores["mixed"] = {}
    for metric in ("lb", "contains", "exact"):

        def grid(data, base=False, metric=metric):
            return np.array(
                [
                    [
                        data[k, m]["base"][metric]
                        if base
                        else data[k, m]["versions"]["test"]["score"][metric]
                        for k in ids
                    ]
                    for m in ("prompt", "delayed")
                ]
            )

        bf = grid(cand, True)
        assert np.array_equal(bf, grid(ref, True))
        a, b = grid(ref), grid(cand)
        samples = {}
        for d in (0, 8, 15, 22, 30):
            mask = (order < d).astype(np.int32)

            def total(data, mask=mask):
                return data[mask, index].sum(1)

            den = total(bf)
            valid = den > 0

            def detail(data, den=den, valid=valid, total=total):
                perf = 100 * total(data)[valid] / den[valid]
                return {
                    "mean": float(perf.mean()),
                    "p10": float(np.percentile(perf, 10)),
                    "below95": float(np.mean(perf < 95)),
                }

            samples[str(d)] = {
                "valid": int(valid.sum()),
                "fit176": detail(a),
                "spectrum197": detail(b),
            }
        scores["mixed"][metric] = samples
    (HERE / "results/risk.json").write_text(
        json.dumps(scores, indent=2, allow_nan=False) + "\n"
    )
    print(scores)


if __name__ == "__main__":
    summarize()
