"""Post-lock descriptive analysis using scores only. No candidate selection."""

import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "fresh174"))
from report import paired, samples
from settings import JOB, read, sha


def main():
    original = HERE.parent / "fresh174/results"
    control = HERE.parent / "response175"
    prior = read(original / "1021433-audit.json")
    previous = read(control / "results/1021964-audit.json")
    current = read(HERE / "results/1022276-audit.json")
    summary = read(HERE / "results/1022276.json")
    assert (
        prior["plan_sha256"]
        == previous["plan"]
        == current["plan"]
        == sha((original / "plan.json").read_bytes())
    )
    assert previous["locks"] == {"route175": read(control / "locked.json")["sha256"]}
    assert current["locks"] == {"project175": read(HERE / "locked.json")["sha256"]}
    out = {"job": JOB, "repetitions": 10000, "plan": current["plan"]}
    for name, rows in current["groups"].items():
        previous_scores = {x["id"]: x for x in previous["groups"][name]}
        old = {x["id"]: x for x in prior["scores"] if x["group"] == name}
        assert set(previous_scores) == set(old) == {r["id"] for r in rows}
        order = []
        for r in rows:
            a, b = old[r["id"]], previous_scores[r["id"]]
            assert all(a[k] == b[k] == r[k] for k in ("id", "doc", "task", "bf16"))
            order.append(
                {**r, "balanced174": a["balanced174"], "route175": b["route175"]}
            )
        before = {
            p["key"]: (p["raw"], p["route175"]["size"])
            for p in previous["packets"][name]
        }
        after = {
            p["key"]: (p["raw"], p["project175"]["size"])
            for p in current["packets"][name]
        }
        assert (
            len(before)
            == len(previous["packets"][name])
            == len(current["packets"][name])
        )
        assert before == after
        result = {"packets_identical_size": len(before)}
        for comparator in ["balanced174", "route175"]:
            count, bf, ref, test = samples(order, ("bf16", comparator, "project175"))
            assert abs(test[0] - summary[name]["compressed"]) < 1e-8
            valid = bf > 0
            result[comparator] = {
                "absolute_score_change_pp": paired(100 * (test - ref) / count),
                "performance_change_pp": paired(100 * (test - ref)[valid] / bf[valid]),
                "higher": sum(r["project175"] > r[comparator] for r in order),
                "lower": sum(r["project175"] < r[comparator] for r in order),
            }
        out[name] = result
    print(out)
    (HERE / "results/paired.json").write_text(
        json.dumps(out, indent=2, allow_nan=False) + "\n"
    )


if __name__ == "__main__":
    main()
