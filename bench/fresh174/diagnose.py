"""Exploratory paired breakdown, using only saved scores and validity flags."""

import json
import sys
from collections import Counter

from settings import HERE, read, sha

run = sys.argv[1]
out = HERE / "results"
audit = read(out / f"{run}-audit.json")
summary = read(out / f"{run}.json")
assert (
    audit["plan_sha256"]
    == sha((out / "plan.json").read_bytes())
    == summary["plan_sha256"]
)


def status(row, model):
    if row["invalid"][model]:
        assert row[model] == 0
        return "invalid"
    return "correct" if row[model] else "wrong_letter"


def compare(rows, base, model):
    counts = Counter((status(row, base), status(row, model)) for row in rows)
    states = ["correct", "wrong_letter", "invalid"]
    info = {b: {k: counts[b, k] for k in states} for b in states}
    assert sum(sum(group.values()) for group in info.values()) == 340
    assert sum(info["correct"].values()) == summary["main"][group][base]["sum"]
    assert (
        sum(x["correct"] for x in info.values()) == summary["main"][group][model]["sum"]
    )
    assert (
        sum(x["invalid"] for x in info.values())
        == summary["main"][group][model]["invalid"]
    )
    return info


result = {}
for group in ["quality_delayed", "quality_prompt"]:
    rows = [a for a in audit["scores"] if a["group"] == group]
    assert len(rows) == len({a["id"] for a in rows}) == 340
    result[group] = {
        a + "_to_" + b: compare(rows, a, b)
        for a, b in [
            ("bf16", "balanced174"),
            ("bf16", "final"),
            ("final", "balanced174"),
        ]
    }
print(json.dumps(result, indent=2))
(out / f"{run}-format.json").write_text(json.dumps(result, indent=2) + "\n")
