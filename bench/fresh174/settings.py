"""Pinned data, model variants and paths. Reference answers are only used in grading."""

import hashlib
import json
import os
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
WORK = Path(os.environ["KV_WORK"])
STORE = WORK / "fresh174"
JOB = os.environ["SLURM_ARRAY_JOB_ID"]
SHARD = int(os.environ["SLURM_ARRAY_TASK_ID"])
TMP = Path(os.environ["SCRATCH_EVAL"])
QREV = "4892b065e6a40f44fa61bc406df4c35fe91e9290"
QFILE = STORE / ("quality-" + QREV + ".parquet")
QHASH = "110ec89895d7fb0ea273d2689fc5f69b2031a837ec5c4eabf2ab098d0561655f"
sys.path.insert(0, str(HERE.parent))
sys.path.insert(0, str(HERE.parent / "ruler"))
sys.path.insert(0, str(HERE.parent / "distill"))
from protocol import LOCK


def read(path):
    return json.loads(path.read_bytes())


def sha(data):
    return hashlib.sha256(data).hexdigest()


def norm(s):
    return " ".join(s.casefold().split())


def verify():
    locks = {
        "balanced174": read(HERE.parent / "rate174/balanced174.json"),
        "final": LOCK,
    }
    for name, lock in locks.items():
        folder = ROOT / "highrate/submissions" / name
        for part, h in lock.items():
            assert sha((folder / part).read_bytes()) == h
    return locks
