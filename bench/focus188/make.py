"""Assemble one portable Python file with no external dependency beyond the contest API."""

import hashlib
import json
import shutil
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
SUB = HERE.parents[1] / "highrate" / "submissions"


def digest(file):
    return hashlib.sha256(file.read_bytes()).hexdigest()


def build():
    def read(name):
        path = SUB / name
        lock = json.loads((HERE.parent / name / (name + ".json")).read_bytes())
        assert all(digest(path / k) == v for k, v in lock.items())
        return (path / "compress.py").read_text()

    def span(s, left, right):
        return s[s.index(left) : s.index(right, s.index(left) + 1)]

    def replace(base, src, left, right):
        return base.replace(span(base, left, right), span(src, left, right))

    raw = read("exact185")
    aux = read("pool185")
    raw = raw.replace(
        span(raw, "    @torch.inference_mode()\n    def compress", "    def finalize"),
        (HERE / "entry.inc").read_text(),
    )
    raw = replace(raw, aux, "    def allocate", "    @torch.inference_mode()")
    raw = replace(raw, aux, "def measure(", "def fit(")
    raw = raw.replace("range(96 if extend", "range(64 if extend")
    raw = raw.replace(
        "def sample_future(obj, kv, ids):", "def sample_queries(kv, probes):"
    ).replace("zip(kv, future_queries(obj, kv, ids))", "zip(kv, probes)")
    raw = raw.replace(span(raw, "def capacity(", "def encode_delta("), "")
    raw = raw.replace(
        span(raw, "def fit_cost(", "def ans_tables("),
        span(aux, "def design(", "def choose_direct(")
        + (HERE / "sweep.inc").read_text(),
    )
    raw += "\n" + span(
        (HERE / "full.py").read_text(), "def projection(", "def variants("
    )
    return raw


if __name__ == "__main__":
    name = sys.argv[1]
    dst = SUB / name
    dst.mkdir(exist_ok=True)
    assert not (HERE / "locked.json").exists()
    if len(sys.argv) == 2:
        (dst / "compress.py").write_text(build())
        shutil.copyfile(SUB / "exact185/assets.pt", dst / "assets.pt")
    else:
        lock = {k: digest(dst / k) for k in ("compress.py", "assets.pt")}
        print(lock)
        (HERE / (name + ".json")).write_text(json.dumps(lock, indent=2) + "\n")
