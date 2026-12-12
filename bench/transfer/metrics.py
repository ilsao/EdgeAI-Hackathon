"""Compute all holdout metrics from paired scores. Does not load text or answers."""

import collections
import functools
import json
import operator
import os
import random
import sys
from pathlib import Path

profile = os.getenv("KV_PROFILE", "transfer")
assert profile in {
    "distill",
    "latent",
    "transfer",
    "spectral",
    "broad",
    "broad100",
    "blend",
    "blend100",
}
root = (
    Path(os.environ.get("KV_WORK", f"/work/{os.environ['USER']}/edgeai-kv")) / profile
)
plan = json.loads((root / sys.argv[1] / "plan.json").read_text())
rows = functools.reduce(
    operator.iadd,
    [json.loads((root / sys.argv[2] / f"{i}.json").read_text()) for i in range(16)],
    [],
)
expected = {
    "transfer": 240,
    "latent": 320,
    "distill": 320,
    "spectral": len(plan["rows"]),
    "broad": len(plan["rows"]),
    "broad100": len(plan["rows"]),
    "blend": len(plan["rows"]),
    "blend100": len(plan["rows"]),
}[profile]
assert (
    0
    < expected
    <= (640 if profile in {"broad", "broad100", "blend", "blend100"} else 480)
)
assert (
    len({r["id"] for r in rows})
    == len(rows)
    == len({r["context_sha256"] for r in rows})
    == expected
)
assert {r["id"] for r in rows} == {r["id"] for r in plan["rows"]}
assert all(
    4096 <= r["cut"] < r["length"] <= 16384 and r["raw"] == 147456 * r["cut"]
    for r in rows
)


def metrics(rows):
    result = {f: sum(r[f] for r in rows) for f in ("base", "pred", "raw", "size")}
    result["n"] = len(rows)
    result["performance"] = (
        100 * result["pred"] / result["base"] if result["base"] else None
    )
    result["ratio"] = result["raw"] / result["size"]
    result["min_ratio"] = min(r["raw"] / r["size"] for r in rows)
    result["peak_GiB"] = max(r["peak"] for r in rows) / 2**30
    result["seconds_max"] = max(r["seconds"] for r in rows)
    result["seconds_mean"] = sum(r["seconds"] for r in rows) / len(rows)
    result["over_time"] = sum(r["seconds"] > 60 for r in rows)
    return result


tasks = collections.defaultdict(list)
for r in rows:
    tasks[r["task"]].append(r)
result = metrics(rows)
rng = random.Random(745398)
replicas = []
for i in range(10000):
    sample = [r for group in tasks.values() for r in rng.choices(group, k=len(group))]
    replicas.append(
        100 * sum(r["pred"] for r in sample) / sum(r["base"] for r in sample)
    )
replicas.sort()
result["bootstrap_95"] = [replicas[250], replicas[9749]]
print(json.dumps(result, indent=2))
out = Path(__file__).resolve().parents[1] / profile / "results"
out.mkdir(exist_ok=True)
(out / "holdout.json").write_text(
    json.dumps(
        {
            "plan_job": sys.argv[1],
            "job": sys.argv[2],
            "sha256": plan["lock"],
            "overall": result,
            "by_task": {k: metrics(v) for k, v in sorted(tasks.items())},
            "rows": rows,
        },
        indent=2,
    )
    + "\n"
)
