"""Assemble only completed dev shard files from the two allocations."""

import hashlib
import json
import sys
import time

import output
import pooldev
import validate
from shared185 import f


def combine(current, prior):
    jobs = [prior if 4 <= idx < 8 else current for idx in range(16)]
    manifest = {}
    for stage in ("short", "actual"):
        ts = time.monotonic()
        for idx, j in enumerate(jobs):
            src = pooldev.result(stage, j, idx)
            while not src.exists():
                if time.monotonic() - ts > 360:
                    raise TimeoutError(src)
                time.sleep(3)
            time.sleep(0.2)
            blob = src.read_bytes()
            assert json.loads(blob)
            dst = pooldev.result(stage, current, idx)
            if j != current:
                if dst.exists():
                    assert blob == dst.read_bytes()
                else:
                    dst.write_bytes(blob)
            manifest[src.name] = [j, hashlib.sha256(blob).hexdigest()]
        validate.report(stage, current + "," + current)
        if stage == "short":
            output.summarize(stage, current)
    (pooldev.HERE / "results" / "dev-shards.json").write_text(
        json.dumps(manifest, indent=2) + "\n"
    )


if __name__ == "__main__" and not f.shard:
    combine(*sys.argv[1:3])
