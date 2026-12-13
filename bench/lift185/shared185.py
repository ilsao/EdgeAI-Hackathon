"""Frozen predecessor and fixed development cohorts."""

import hashlib
import json
from pathlib import Path

import torch
from panel176 import f

HERE = Path(__file__).resolve().parent
STORE = f.WORK / "lift185"
OLD = f.ROOT / "highrate/submissions/fit176"


def predecessor(model, tok):
    lock = json.loads((HERE.parent / "fit176/fit176.json").read_bytes())
    assert all(
        hashlib.sha256((OLD / name).read_bytes()).hexdigest() == value
        for name, value in lock.items()
    )
    return f.codec(OLD / "compress.py", 1, model, tok)


def folder(job=None):
    d = STORE / (str(job) if job else str(f.job))
    d.mkdir(parents=True, exist_ok=True)
    return d


def write(name, info):
    text = json.dumps(info, ensure_ascii=False, indent=2, allow_nan=False)
    (HERE / "results" / (name + ".json")).write_text(text + "\n")
    print(text, flush=True)


def common_model():
    torch.cuda.set_per_process_memory_fraction(
        min(1.0, 32 * 2**30 / torch.cuda.get_device_properties(0).total_memory)
    )
    with torch.inference_mode(False):
        return f.load_model(), f.tokenizer()
