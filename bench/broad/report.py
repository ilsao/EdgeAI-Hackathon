"""Summarize document diagnostics, never official performance."""

import json
import os
import sys
from pathlib import Path
from statistics import mean

root = Path(os.getenv("KV_WORK", f"/work/{os.environ['USER']}/edgeai-kv")) / "broad"


def aggregate(job):
    rows = [
        r
        for f in sorted((root / job).glob("*.json"))
        for r in json.loads(f.read_text())
    ]
    if not rows:
        return {}
    result = {}
    for name in rows[0]:
        scores = [r[name] for r in rows]
        out = {"n": len(rows)}
        for metric in ("kl", "tv", "agree", "first"):
            parts = [mean(s[metric][j] for s in scores) for j in range(6)]
            out[metric] = mean(parts)
            out[metric + "_parts"] = parts
        out["ratio"] = sum(s["raw"] for s in scores) / sum(s["size"] for s in scores)
        out["min_ratio"] = min(s["raw"] / s["size"] for s in scores)
        out["peak"] = max(s["peak"] for s in scores)
        out["enc"] = max(s["enc"] for s in scores)
        result[name] = out
    return result


if __name__ == "__main__":
    for job in sys.argv[1:]:
        print(job)
        for name, d in aggregate(job).items():
            print(
                name,
                d["n"],
                *[
                    f"{k}={d[k]:.4f}"
                    for k in (
                        "kl",
                        "tv",
                        "agree",
                        "first",
                        "ratio",
                        "min_ratio",
                        "peak",
                        "enc",
                    )
                ],
                "kl parts",
                *[round(x, 3) for x in d["kl_parts"]],
            )
