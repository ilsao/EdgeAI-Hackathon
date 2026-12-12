"""Recheck provenance and summarize the fixed cohort without case-level inspection."""

import collections
import hashlib
import json
import os
import random
import sys
from pathlib import Path

from summary import here, main, rows


def run():
    split, job, label, verify = sys.argv[1:5]
    assert split == "validation" and label.isidentifier()
    tag = "" if label == "refined" else f"-{label}"
    if tag:
        gate = json.loads((here / "results" / f"gate{tag}.json").read_text())
        assert gate["eligible"] and gate["label"] == label
    lock = json.loads((here.parent / label / "freeze.json").read_text())
    folder = here.parents[1] / "highrate/submissions" / label
    for k, v in lock.items():
        assert hashlib.sha256((folder / k).read_bytes()).hexdigest() == v
    stress = json.loads(
        (Path(os.environ["KV_WORK"]) / label / verify / "stress.json").read_text()
    )
    assert stress["sha256"] == lock
    if tag:
        assert lock == gate["hash"]
    (here / f"results/stress{tag}.json").write_text(json.dumps(stress, indent=2) + "\n")
    main()
    control = json.loads((here.parent / "blend/results/holdout.json").read_text())
    baseline = {r["id"]: r for r in control["rows"]}
    allrows = rows(job)
    groups = collections.defaultdict(list)
    for r in allrows:
        original = baseline[r["id"]]
        assert all(
            r[k] == original[k]
            for k in ("raw", "size", "context_sha256", "cut", "length", "limit", "task")
        )
        groups[r["task"]].append(
            (original["base"], r["base"], original["pred"], r["pred"])
        )

    def diff(samples):
        a, b, c, d = map(sum, zip(*samples, strict=True))
        return 100 * (d / b - c / a)

    rng = random.Random(18978)
    draws = sorted(
        diff([r for group in groups.values() for r in rng.choices(group, k=len(group))])
        for _ in range(10000)
    )
    result = {
        "job": job,
        "stress_job": verify,
        "lock": lock,
        "split": split,
        "cohort": json.loads((here / "cohorts.json").read_text())[split],
        "equal_packet_sizes": True,
        "control_job": control["job"],
        "control": control["overall"],
        "candidate": json.loads((here / "results" / f"{split}-{job}.json").read_text())[
            "overall"
        ],
        "performance_difference": diff([r for g in groups.values() for r in g]),
        "difference_interval95": [draws[250], draws[9749]],
    }
    print(json.dumps(result, indent=2))
    (here / f"results/paired{tag}.json").write_text(json.dumps(result, indent=2) + "\n")


if __name__ == "__main__":
    run()
