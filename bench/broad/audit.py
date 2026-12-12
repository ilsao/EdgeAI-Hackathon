"""Check split provenance without reading prompts, answers or performance results."""

import hashlib
import json
import os
import sys
from pathlib import Path

here = Path(__file__).resolve().parent
work = Path(os.getenv("KV_WORK", f"/work/{os.environ['USER']}/edgeai-kv"))
historical = [
    "manifest.json",
    "highrate_v1/holdout.json",
    "highrate_v1/confirm-set.json",
    "highrate_v1/audit-set.json",
    "kvzip_stack/fresh.json",
]
old = {r["id"] for f in historical for r in json.loads((work / f).read_text())}
assert len(old) == 500
plans = ["transfer/1017138", "distill/1017432", "latent/1017940", "spectral/1018303"]
earlier = [
    r for f in plans for r in json.loads((work / f / "plan.json").read_text())["rows"]
]
previous = old | {r["id"] for r in earlier}
assert len(previous) == 1860
manifest = work / "broad" / sys.argv[1] / "plan.json"
plan = json.loads(manifest.read_text())
assert plan["lock"] == json.loads((here / "freeze.json").read_text())
rows = plan["rows"]
peer = json.loads((work / "broad100" / sys.argv[1] / "plan.json").read_text())
assert rows == peer["rows"]
assert peer["lock"] == json.loads((here.parent / "broad100/freeze.json").read_text())
ids = {r["id"] for r in rows}
hashes = {r["context_sha256"] for r in rows}
assert 0 < len(rows) == len(ids) == len(hashes) <= 640
assert all(4096 <= r["cut"] < r["length"] <= 16384 for r in rows)
assert not ids & previous
assert not hashes & {r["context_sha256"] for r in earlier}
result = {
    "sha256": plan["lock"],
    "second_sha256": peer["lock"],
    "identical_rows": True,
    "plan_sha256": hashlib.sha256(manifest.read_bytes()).hexdigest(),
    "plan_job": sys.argv[1],
    "n": len(rows),
    "task_count": len({r["task"] for r in rows}),
    "historical_id_count": len(previous),
    "historical_id_overlap": len(previous & ids),
    "prior_holdout_context_count": len(earlier),
    "prior_holdout_context_overlap": len(
        hashes & {r["context_sha256"] for r in earlier}
    ),
    "prefix_range": [min(r["cut"] for r in rows), max(r["cut"] for r in rows)],
    "input_range": [min(r["length"] for r in rows), max(r["length"] for r in rows)],
}
(here / "results/split.json").write_text(json.dumps(result, indent=2) + "\n")
print(json.dumps(result, indent=2))
