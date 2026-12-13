"""Precommitted development-only screen for one optional validation candidate."""

import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent


def get(where):
    return json.loads((HERE / where).read_bytes())


def choose(job):
    train = get("results/novels.json")
    aux = get("results/blocks.json")
    pilot = get("results/projection.json")
    q = train["summary"]
    p = aux["arms"]
    assert train["job"] == aux["job"] == pilot["job"] == job
    assert not any(get("../fusion200/results/overlap.json").values())
    assert aux["n"] == 240
    for name in ("bf16", "consistent", "fold", "spectrum"):
        for metric in ("strict", "restricted", "leading"):
            assert (
                q[name][metric]
                == get("../fusion200/results/formats.json")["summary"][name][metric]
            )
    assert sum(r["n"] for r in q["bf16"]["strict"]["by_style"]) == 1120
    baseline = "consistent"

    def comparison(k):
        a, b = q[k], q[baseline]
        c, d = p[k], p[baseline]
        delta = [
            100
            * (a["strict"]["correct"] - b["strict"]["correct"])
            / q["bf16"]["strict"]["correct"],
            100 * (c["correct"] - d["correct"]) / 987.0,
            c["perf"][0] - d["perf"][0],
        ]
        forms = [a[m]["correct"] - b[m]["correct"] for m in ("leading", "restricted")]
        return {
            "pp": delta,
            "format_delta": forms,
            "mean": sum(delta) / 3,
            "eligible": (
                min(delta) >= -1.0
                and sum(v >= 0 for v in delta) >= 2
                and sum(delta) > 0
                and sum(forms) >= 0
                and min(c["ratio"], a["ratio"]) >= 175
            ),
        }

    scores = {k: comparison(k) for k in ("light", "value", "dual", "binary")}
    candidates = [k for k in scores if scores[k]["eligible"]]
    chosen = max(candidates, key=lambda k: scores[k]["mean"], default=None)
    # Keep the exploratory candidate separate from passing the development screen.
    report = {
        "job": job,
        "scores": scores,
        "eligible_pick": chosen,
        "pick": chosen or "value",
    }
    print(report)
    (HERE / "selection.json").write_text(
        json.dumps(report, indent=2, allow_nan=False) + "\n"
    )


if __name__ == "__main__":
    assert sys.argv[1] == "report"
    choose(sys.argv[2])
