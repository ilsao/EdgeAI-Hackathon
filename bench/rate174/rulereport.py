import hashlib
import json
import os
import sys
from pathlib import Path

from report import paired, summary

here = Path(__file__).resolve().parent
original = here.parent / "ruler/results"
fingerprint = hashlib.sha256((original / "plan.json").read_bytes()).hexdigest()
prior = {r["id"]: r for r in json.loads((original / "rows.json").read_bytes())}
job = sys.argv[1]
parts = [
    json.loads((Path(os.environ["KV_WORK"]) / "ruler" / job / f"{i}.json").read_bytes())
    for i in range(16)
]
assert all(
    r["plan_sha256"] == fingerprint and r["lock"] == parts[0]["lock"] for r in parts
)
rows = [r for part in parts for r in part["rows"]]
assert len(rows) == 128 and {r["id"] for r in rows} == prior.keys()
assert all(prior[r["id"]]["base"] == r["base"] for r in rows)
report = {
    "job": job,
    "report": os.environ["SLURM_ARRAY_JOB_ID"],
    "plan": fingerprint,
    "hashes": parts[0]["lock"],
}
for prefix in ("all", "niah", "other", "qa", "vt", "cwe", "fwe"):
    match = [
        r
        for r in rows
        if prefix == "all"
        or (prefix == "other" and not prior[r["id"]]["task"].startswith("niah"))
        or prior[r["id"]]["task"].startswith(prefix)
    ]
    scores = paired([r["pred"] for r in match], [r["base"] for r in match])
    scores.update(
        n=len(match), ratio=sum(r["raw"] for r in match) / sum(r["size"] for r in match)
    )
    report[prefix] = scores
    print(prefix, scores)
report["item_ratio"] = summary([r["raw"] / r["size"] for r in rows])
for key in ("restore", "seconds", "enc", "decode"):
    report[key] = summary([r[key] for r in rows])
report["peak_GiB"] = max(x["peak"] for x in rows) / 2**30
(here / "results" / (job + ".json")).write_text(json.dumps(report, indent=2) + "\n")
