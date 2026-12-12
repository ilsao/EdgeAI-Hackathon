"""Compare development-only aggregate results, including a batching control."""

import json
import random
import sys
from collections import defaultdict

from summary import check, here, rows


def run(job):
    data = rows(job)
    check(data, "dev")
    keys = list(data[0]["pred"])
    assert keys[0] == "p1" and all(list(x["pred"]) == keys for x in data)

    def total(key):
        return sum(r[key] for r in data)

    def stats(key):
        return 100 * sum(r["pred"][key] for r in data) / total("base")

    groups = defaultdict(list)
    for r in data:
        groups[r["task"]].append(r)
    info = {
        "n": len(data),
        "mode": data[0].get("mode", "batch"),
        "job": job,
        "ratio": total("raw") / total("size"),
        "base": total("base"),
        "serial_control": 100 * total("reference") / total("base"),
        (
            "single_control_changed_scores"
            if data[0].get("mode") == "single"
            else "batch_control_changed_scores"
        ): sum(r["reference"] != r["pred"]["p1"] for r in data),
        "performance": {k: stats(k) for k in keys},
        "paired_diff95": {},
    }
    for k in keys[1:]:
        rng = random.Random(4161)
        diff = []
        for _ in range(5000):
            selected = [
                r for group in groups.values() for r in rng.choices(group, k=len(group))
            ]
            diff.append(
                100
                * sum(r["pred"][k] - r["pred"]["p1"] for r in selected)
                / sum(r["base"] for r in selected)
            )
        diff.sort()
        info["paired_diff95"][k] = [diff[125], diff[4874]]
    print(json.dumps(info, indent=2))
    (here / "results" / f"compare-{job}.json").write_text(
        json.dumps(info, indent=2) + "\n"
    )


if __name__ == "__main__":
    run(sys.argv[1])
