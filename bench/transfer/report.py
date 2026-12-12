"""Aggregate independent probes by context, without inspecting predictions."""

import functools
import json
import operator
import os
import sys
from collections import Counter
from pathlib import Path

root = (
    Path(os.environ.get("KV_WORK", f"/work/{os.environ['USER']}/edgeai-kv"))
    / "transfer"
)
for job in sys.argv[1:]:
    rows = functools.reduce(
        operator.iadd,
        (json.loads(p.read_text()) for p in (root / job).glob("*.json")),
        [],
    )
    if "PART" in os.environ:
        rows = [r for r in rows if (r["id"] >= 32) == (os.environ["PART"] == "dense")]
    print(job, len(rows), Counter(r["id"] % 8 for r in rows))
    if not rows:
        continue

    def group(extract, rows=rows):
        return [
            sum(sum(extract(r)) for r in rows if r["id"] % 8 == mode)
            for mode in range(8)
        ]

    base = group(lambda r: r["base"])
    print("baseline", base, sum(base))
    for name in rows[0]["arms"]:
        arms = [r["arms"][name] for r in rows]
        pts = group(lambda r, name=name: r["arms"][name]["points"])
        print(
            name,
            pts,
            sum(pts),
            f"perf {100 * sum(pts) / max(1, sum(base)):.2f} agree",
            sum(sum(a["agree"]) for a in arms),
            "ratio",
            round(sum(r["raw"] for r in rows) / sum(a["bytes"] for a in arms), 2),
            "max sec",
            round(max(max(a["times"]) for a in arms), 2),
        )
