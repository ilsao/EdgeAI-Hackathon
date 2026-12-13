"""Fixed public inputs and local candidate identities. No access to OJ data."""

import hashlib
import json
import os
from pathlib import Path

HERE = Path(__file__).resolve().parent
BENCH = HERE.parent
ROOT = BENCH.parent
WORK = Path(os.environ["KV_WORK"])
DATA = WORK / "oj-proxy-v1"
GROUPS = dict(
    single=20, multi=20, extract=15, mc=15, integrate=10, trace=10, retrieve=10
)
PARTS = {"dev": 2, "replication": 6, "blind": 2}
BINS = ("4-8k", "8-12k", "12-16k")
OBSERVED = {
    "final": ["A", 174.84, 88.67],
    "fit176": ["B", 176.58, 93.67],
    "sentry192": ["C", 187.66, 90.64],
}
BASE = "spectrum197"
NAMES = (*OBSERVED, BASE, "jointkv")
FILES = ROOT / "highrate/submissions"


def read(p):
    return json.loads(p.read_bytes())


def save(p, obj):
    p.parent.mkdir(exist_ok=True, parents=True)
    tmp = p.with_suffix(f".{os.getpid()}.tmp")
    tmp.write_text(
        json.dumps(obj, indent=2, allow_nan=False, ensure_ascii=False) + "\n"
    )
    tmp.replace(p)


def sha(p):
    with p.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def sources():
    paths = {}
    for line in (HERE / "sources.tsv").read_text().splitlines():
        name, h, url = line.split()
        path = DATA / "source" / (name + ".parquet")
        assert sha(path) == h, name
        paths[name] = path
    return paths


def locks():
    result = {}
    for name in NAMES:
        if name == "final":
            verified = read(BENCH / "fixed/results/final.json")["sha256"]
        else:
            group = "tradeoff" if name == "jointkv" else name
            verified = read(BENCH / group / (name + ".json"))
        assert set(verified) == {"compress.py", "assets.pt"}
        assert all(sha(FILES / name / file) == h for file, h in verified.items())
        result[name] = verified
    return result
