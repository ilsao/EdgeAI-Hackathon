"""Assemble only completed dev shard files from the two allocations."""

import hashlib
import json
import sys
import time

import output
import pooldev
import validate
from shared185 import f


def combine(current, prior, repair):
    jobs = [prior if 4 <= idx < 8 else current for idx in range(16)]
    manifest = {}
    for stage in ("short", "actual"):
        ts = time.monotonic()
        for idx, j in enumerate(jobs):
            if stage == "actual" and idx in (10, 13):
                j = repair
            src = pooldev.result(stage, j, idx)
            while not src.exists():
                if time.monotonic() - ts > 360:
                    raise TimeoutError(src)
                time.sleep(3)
            time.sleep(0.2)
            blob = src.read_bytes()
            assert json.loads(blob)
            dst = pooldev.result(stage, f.job, idx)
            if j != f.job:
                if dst.exists():
                    assert blob == dst.read_bytes()
                else:
                    dst.write_bytes(blob)
            manifest[src.name] = [j, hashlib.sha256(blob).hexdigest()]
        validate.report(stage, f.job + "," + f.job)
        if stage == "short":
            output.summarize(stage, f.job)
    (pooldev.HERE / "results" / "dev-shards.json").write_text(
        json.dumps(manifest, indent=2) + "\n"
    )


if __name__ == "__main__" and not f.shard:
    combine(*sys.argv[1:4])
