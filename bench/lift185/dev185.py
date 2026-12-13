"""Report development stages in their current Slurm allocation."""

import json
import sys

from pilot185 import report
from shared185 import f, folder, write


def summarize(job, name):
    if name != "wire":
        return report(job, name)
    rows = [
        r
        for sh in range(16)
        for r in json.loads((folder(job) / f"wire-{sh}.json").read_bytes())
    ]
    assert len(rows) == 240 and all(r["ok"] for r in rows)
    data = {}
    for tag in ("race", "delayed", "prompt"):
        group = [r for r in rows if r["tag"] == tag]
        raw = sum(r["n"] for r in group) * 147456
        data[tag] = {
            "n": len(group),
            "original": raw / sum(r["old"] for r in group),
            "new": raw / sum(r["new"] for r in group),
            "min": min(r["ratio"] for r in group),
            "below": sum(r["ratio"] < 185.05 for r in group),
            "encode": sum(r["encode"] for r in group) / len(group),
            "decode": sum(r["decode"] for r in group) / len(group),
        }
    write(job + "-wire", data)


if __name__ == "__main__":
    if sys.argv[1] == "calibrate":
        from train185 import train

        if not (folder() / f"affine-{f.shard}.pt").exists():
            train(int(sys.argv[2]))
    elif sys.argv[1] == "plus":
        from plus185 import run

        run()
    elif f.shard == 0:
        for name in sys.argv[2:]:
            summarize(sys.argv[1], name)
