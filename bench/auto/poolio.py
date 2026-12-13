"""Single-writer state and immutable requests on shared storage."""

import hashlib
import json
import os
import time
import uuid
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
WORK = Path(os.environ.get("KV_WORK", f"/work/{os.environ['USER']}/edgeai-kv"))
POOL = Path(os.environ.get("AUTO_POOL", str(WORK / "auto-v1")))
RANK = int(os.environ.get("SLURM_PROCID", "0"))


def read(p):
    return json.loads(p.read_bytes())


def digest(v):
    return hashlib.sha256(v).hexdigest()


def sha(p):
    return digest(p.read_bytes())


def freeze(val):
    return digest(json.dumps(val, sort_keys=True, allow_nan=False).encode())


def write(p, value):
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_name(f".{p.name}.{uuid.uuid4().hex}")
    tmp.write_text(json.dumps(value, sort_keys=True, allow_nan=False) + "\n")
    tmp.replace(p)


def task_id():
    return uuid.uuid4().hex


def make_dirs():
    for sub in (
        "inbox",
        "tasks",
        "results",
        "heart",
        "events",
        "bundles",
        "data",
        "runs",
        "archive",
        "accepted",
    ):
        (POOL / sub).mkdir(parents=True, exist_ok=True)


def beat(rank, lease, stage):
    write(
        POOL / "heart" / f"{rank}.json",
        {
            "job": os.environ.get("SLURM_JOB_ID"),
            "rank": rank,
            "lease": lease,
            "phase": stage,
            "time": time.time(),
        },
    )
