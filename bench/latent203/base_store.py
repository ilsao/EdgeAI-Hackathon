"""Development cache. Only neutral prefix packets, never suffixes or answer fields."""

import hashlib
import io
import json
import os
from functools import lru_cache

import torch
from cache185 import fingerprint
from compact import expand_fields, flatten_fields
from fd import f

ROOT = f.WORK / "dev-prefix-v1"
CODEC = f.ROOT / "highrate/submissions/refine198"


def sha(raw):
    return hashlib.sha256(raw).hexdigest()


@lru_cache(maxsize=1)
def version():
    lock = json.loads((f.ROOT / "bench/refine198/refine198.json").read_bytes())
    assert all(sha((CODEC / key).read_bytes()) == val for key, val in lock.items())
    return lock


def path(job, section, ids):
    assert section in ("novels", "blocks")
    return ROOT / str(job) / section / (fingerprint(ids) + ".pt")


def save(section, ids, wire, block, room):
    # Neutral offsets, before the experiment-specific head selection.
    p = path(f.job, section, ids)
    p.parent.mkdir(exist_ok=True, parents=True)
    blob = io.BytesIO()
    torch.save(flatten_fields((wire, block, False)), blob)
    raw = blob.getvalue()
    out = {
        "sha256": sha(raw),
        "digest": p.stem,
        "room": room,
        "locked": version(),
        "length": ids.numel(),
        "raw": raw,
    }
    tmp = p.with_suffix(f".{os.getpid()}.{f.shard}.tmp")
    torch.save(out, tmp)
    tmp.replace(p)
    return len(raw)


def load(job, section, ids):
    p = path(job, section, ids)
    x = torch.load(p, map_location="cpu", weights_only=True)
    assert (
        x["locked"] == version()
        and x["digest"] == p.stem
        and x["length"] == ids.numel()
        and x["sha256"] == sha(x["raw"])
    )
    raw = torch.load(io.BytesIO(x["raw"]), map_location="cpu", weights_only=True)
    wire, block, direct = expand_fields(raw)
    assert not direct and (x["room"] > 2560) == (block is not None)
    return wire, block, x["room"]
