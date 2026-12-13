"""Aggregate paired development jobs. Keep diagnostics separate from validation."""

import json
import os
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
BASE = Path(os.environ["KV_WORK"]) / "tradeoff/dev"


def summarize(job):
    rows = []
    job, *patches = job.split(",")
    retries = dict(p.split(":") for p in patches)
    for i in range(16):
        part = BASE / retries.get(str(i), job) / f"{i}.json"
        if part.exists():
            rows.extend(json.loads(part.read_text()))
        elif not os.environ.get("PARTIAL"):
            raise FileNotFoundError(part)
    assert len(rows) == len({r["id"] for r in rows})
    stats = {}
    for arm in rows[0]["arms"]:
        a = [r["arms"][arm] for r in rows]
        raw = sum(r["raw"] for r in rows)
        score = sum(r["score"] for r in a)
        stats[arm] = dict(
            n=len(a),
            score=score,
            performance=100 * score / sum(r["arms"]["bf16"]["score"] for r in rows),
            contains=sum(r["contains"] for r in a),
            direct=sum(r["direct"] for r in a),
            ratio=raw / sum(r["size"] for r in a),
            visible=sum(v.get("visible", r["n"] * 288) for v, r in zip(a, rows))
            * 512
            / raw,
            max_time=max(r["total"] for r in a),
            max_codec=max(r["codec"] for r in a),
            peak_gib=max(r["peak"] for r in a),
        )
    print(job, stats)
    if os.environ.get("PARTIAL"):
        return
    path = HERE / "results" / f"dev-{job}.json"
    path.parent.mkdir(exist_ok=True)
    path.write_text(json.dumps(stats, allow_nan=False, indent=2) + "\n")


for job in sys.argv[1:]:
    summarize(job)
