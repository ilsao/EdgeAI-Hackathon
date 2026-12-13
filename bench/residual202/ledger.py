"""Record complete per-shard integrity in the single source job."""

import hashlib
import json
import os
from pathlib import Path

job = os.environ["SLURM_ARRAY_JOB_ID"]
root = Path(os.environ["KV_WORK"])
assert (
    job == os.environ["SLURM_JOB_ID"] + "-202" and int(os.environ["SLURM_PROCID"]) == 0
)
rows = {}
for suite in ("fresh174", "rate174"):
    rows[suite] = []
    for sh in range(16):
        raw = (root / suite / job / f"{sh}.json").read_bytes()
        assert json.loads(raw)
        rows[suite].append(
            {"job": job, "index": sh, "sha256": hashlib.sha256(raw).hexdigest()}
        )
out = Path("bench/residual202/results") / f"{job}-shards.json"
out.write_text(json.dumps(rows, indent=2) + "\n")
