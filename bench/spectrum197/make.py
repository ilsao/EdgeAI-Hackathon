"""Assemble the selected codec. This build script is not part of the submission."""

import hashlib
import json
import shutil
import sys
from pathlib import Path

from differential import differential
from multiref import multi

HERE = Path(__file__).resolve().parent
SUB = HERE.parents[1] / "highrate" / "submissions"


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def build():
    source = SUB / "key196"
    lock = json.loads((HERE.parent / "key196/key196.json").read_text())
    assert all(digest(source / f) == h for f, h in lock.items())
    cfg = json.loads((HERE / "release.json").read_text())
    raw = (source / "compress.py").read_text()
    assert cfg["stream"] == "multi"
    raw = multi(raw)
    if json.loads((HERE / "decision.json").read_bytes())["differential"]:
        raw = differential(raw)
    assert cfg["delayed"] == "equal"
    assert cfg["direct"] == "prior"
    return raw


if __name__ == "__main__":
    name = sys.argv[1]
    assert name == "spectrum197"
    dst = SUB / name
    dst.mkdir(exist_ok=True)
    assert not (HERE / "locked.json").exists()
    if len(sys.argv) == 2:
        (dst / "compress.py").write_text(build())
        shutil.copyfile(SUB / "key196/assets.pt", dst / "assets.pt")
    else:
        lock = {k: digest(dst / k) for k in ("compress.py", "assets.pt")}
        print(lock)
        (HERE / (name + ".json")).write_text(json.dumps(lock, indent=2) + "\n")
