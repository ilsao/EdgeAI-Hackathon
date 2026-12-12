"""Aggregate actual serialized byte counts and LongBench scores from Slurm shards."""

import json
import os
import sys
from pathlib import Path

WORK = Path(os.environ.get("KV_WORK", "/work/" + os.environ["USER"] + "/edgeai-kv"))


def load(job):
    return [
        r
        for path in sorted((WORK / "agnostic" / job).glob("*.json"))
        for r in json.loads(path.read_text())
    ]


def summarize(rows, arm):
    items = [r["arms"][arm] for r in rows]
    ref = sum(r["ref"] for r in rows)
    pts = sum(r["score"] for r in items)
    size = sum(r["bytes"] for r in items)
    raw = sum(r["raw"] for r in rows)
    times = sorted(r["seconds"] for r in items)
    return {
        "n": len(rows),
        "raw": raw,
        "size": size,
        "ratio": round(raw / size, 3),
        "points": round(pts, 5),
        "reference": round(ref, 5),
        "performance": round(100 * pts / ref, 3) if ref else None,
        "avg": round(sum(times) / len(times), 2),
        "max_s": round(max(times), 2),
        "timeouts": sum(t > 60 for t in times),
        "peak_GiB": round(max(r["peak"] for r in items) / 2**30, 2),
    }


if __name__ == "__main__":
    for job in sys.argv[1:]:
        rows = load(job)
        if not rows:
            print(job, "no results")
            continue
        arms = list(rows[0]["arms"])
        for name in arms:
            print(job, name, summarize(rows, name))
        if os.environ.get("TASKS"):
            for task in sorted({r["task"] for r in rows}):
                sub = [r for r in rows if r["task"] == task]
                vals = [sum(r["ref"] for r in sub)]
                vals += [sum(r["arms"][name]["score"] for r in sub) for name in arms]
                print(
                    f"{task:<23} {len(sub):2d} {sum(r['cut'] for r in sub) // len(sub):6d}",
                    " ".join(f"{v:6.2f}" for v in vals),
                )
