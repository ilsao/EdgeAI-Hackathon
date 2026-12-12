"""Compare two precommitted packets on a single cohort without reporting any single case."""

import json
import random
from collections import defaultdict
from pathlib import Path

here = Path(__file__).resolve().parent


def load(name):
    d = here.parent / name
    result = json.loads((d / "results/holdout.json").read_text())
    assert result["sha256"] == json.loads((d / "freeze.json").read_text())
    return result


def run():
    a, b = load("broad"), load("broad100")
    audit = json.loads((here / "results/split.json").read_text())
    assert a["plan_job"] == b["plan_job"] == audit["plan_job"]
    assert len(a["rows"]) == len(b["rows"]) == audit["n"]
    pairs = defaultdict(list)
    for r, s in zip(a["rows"], b["rows"], strict=True):
        assert all(
            r[k] == s[k]
            for k in ("id", "context_sha256", "task", "cut", "length", "raw", "limit")
        )
        pairs[r["task"]].append((r["base"], s["base"], r["pred"], s["pred"]))

    def change(rows):
        base1, base2, high, low = map(sum, zip(*rows, strict=True))
        return 100 * (low / base2 - high / base1)

    rows = [r for group in pairs.values() for r in group]
    rng = random.Random(821059)
    draws = sorted(
        change([r for g in pairs.values() for r in rng.choices(g, k=len(g))])
        for _ in range(10000)
    )
    data = {
        "plan_job": a["plan_job"],
        "n": len(rows),
        "identical_articles": True,
        "baseline_score_mismatches": sum(x != y for x, y, _, _ in rows),
        "broad": a["overall"],
        "broad100": b["overall"],
        "performance_points_broad100_minus_broad": change(rows),
        "paired_interval95": [draws[250], draws[9749]],
    }
    print(json.dumps(data, indent=2))
    (here / "results/paired.json").write_text(json.dumps(data, indent=2) + "\n")


if __name__ == "__main__":
    run()
