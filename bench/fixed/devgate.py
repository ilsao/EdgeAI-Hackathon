"""Enforce the protocol on the packaged codec before the validation stage."""

import hashlib
import json
import os
import sys
from pathlib import Path

from summary import here, main, rows


def run():
    split, job, profile, stress_job = sys.argv[1:5]
    assert split == "dev"
    main()
    summary = json.loads((here / "results" / f"dev-{job}.json").read_text())
    lock = json.loads((here.parent / profile / "freeze.json").read_text())
    assert all(
        hashlib.sha256(
            (here.parents[1] / "highrate/submissions" / profile / k).read_bytes()
        ).hexdigest()
        == v
        for k, v in lock.items()
    )
    stress = json.loads(
        (Path(os.environ["KV_WORK"]) / profile / stress_job / "stress.json").read_text()
    )
    assert stress["sha256"] == lock
    (here / "results" / f"stress-{profile}.json").write_text(
        json.dumps(stress, indent=2) + "\n"
    )
    a = summary["overall"]
    meta = rows(job)
    ref = {r["id"]: r["size"] for r in rows("1019141")}
    summary.update(
        {
            "hash": lock,
            "size_changes": sum(r["size"] != ref[r["id"]] for r in meta),
            "eligible": a["performance"] >= 96
            and round(a["ratio"], 2) > 173.43
            and a["over_time"] == 0
            and summary["baseline_mismatches"] == 0,
        }
    )
    print("eligible", summary["eligible"])
    (here / "results" / f"gate-{profile}.json").write_text(
        json.dumps(summary, indent=2) + "\n"
    )


if __name__ == "__main__":
    run()
