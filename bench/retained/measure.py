"""Measure elapsed time including cold model loads, reporting, and inter-stage waits."""

import json
import re
import statistics
import sys
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def span(x):
    return {
        "min": min(x),
        "median": statistics.median(x),
        "max": max(x),
        "spread": max(x) - min(x),
        "utilization": sum(x) / (len(x) * max(x)) if max(x) else 1,
    }


def read_stage(job, idx, stage, gen, ranks):
    start = []
    finish = []
    active = []
    tokens = 0
    for rank in range(ranks):
        file = ROOT / f"logs/slurm/slurm-{job}-{idx:03d}-{stage}202-rank{rank}.out"
        text = file.read_text()
        assert f"stage {stage} group {job}-{gen}" in text, file

        def times(label, text=text):
            return [
                datetime.fromisoformat(v)
                for v in re.findall(r"^" + label + r" Time: (.+)$", text, re.MULTILINE)
            ]

        start.append(times("Start")[0])
        finish.append(times("End")[-1])
        if stage == "blocks":
            rows = re.findall(
                r"^(?:race|delayed) \d+ (\d+) ([\d.]+)$", text, re.MULTILINE
            )
            active.append(sum(float(t) for n, t in rows))
            tokens += sum(int(n) for n, t in rows)
    measure = {"seconds": int((max(finish) - min(start)).total_seconds())}
    if ranks > 1:
        measure["rank_seconds"] = span(
            [int((b - a).total_seconds()) for a, b in zip(start, finish, strict=True)]
        )
        measure["last_minus_first_finish"] = int(
            (max(finish) - min(finish)).total_seconds()
        )
    if active:
        measure["prefix_seconds"] = span(active)
        measure["bf16_bytes"] = tokens * 147456
    return min(start), max(finish), measure


def workflow(job, gen, first):
    result = {}
    start = None
    end = None
    for delta, (stage, ranks) in enumerate(
        (("screen", 16), ("panel", 1), ("novels", 16), ("blocks", 16), ("review", 1))
    ):
        a, end, measure = read_stage(job, first + delta, stage, gen, ranks)
        result[stage] = measure
        if start is None:
            start = a
        if stage == "panel":
            result["screen_with_report"] = int((end - start).total_seconds())
        if stage == "novels":
            second = a
    result["blocks_novels_report"] = int((end - second).total_seconds())
    result["dev_wall"] = int((end - start).total_seconds())
    return result


def main(job, version, first):
    results = {
        "job": job,
        "version": version,
        "first": first,
        "performance_scope": "development only",
    }
    results["residual202"] = workflow(job, 202, 9)
    a, _, m = read_stage(job, 17, "validate", 202, 16)
    _, b, _ = read_stage(job, 18, "report", 202, 1)
    m["with_report"] = int((b - a).total_seconds())
    assert (
        json.loads((ROOT / "bench/residual202/results/agnostic.json").read_bytes())["n"]
        == 1108
    )
    results["delayed_validation_202"] = m
    results[version] = workflow(job, int(version[-3:]), first)
    path = ROOT / "bench" / version / "results" / "timing.json"
    path.write_text(json.dumps(results, indent=2) + "\n")
    print("Dev wall seconds", results[version]["dev_wall"])


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2], int(sys.argv[3]))
