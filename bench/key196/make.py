"""Assemble the selected codec. This build script is not part of the submission."""

import hashlib
import json
import shutil
import sys
from pathlib import Path

from copy_ans import copied
from seed_ans import seeded

HERE = Path(__file__).resolve().parent
SUB = HERE.parents[1] / "highrate" / "submissions"


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def extract(file, start, end):
    src = (HERE / file).read_text()
    return src[src.index(start) : src.index(end, src.index(start) + 1)]


def build():
    source = SUB / "replay195"
    lock = json.loads((HERE.parent / "replay195/replay195.json").read_text())
    assert all(digest(source / f) == h for f, h in lock.items())
    cfg = json.loads((HERE / "release.json").read_text())
    raw = (source / "compress.py").read_text()
    if cfg["stream"] == "copy":
        raw = copied(raw)
    else:
        assert cfg["stream"] == "seed"
        raw = seeded(raw)
    assert cfg["delayed"] == "equal"
    assert cfg["direct"] == "stop.balance"
    a = raw.index("def contrast(")
    b = raw.index("@torch.inference_mode(False)", a)
    part = extract("../replay195/views_dev.py", "def view_gaps(", "def evidence(")
    part += extract("stop_dev.py", "def stop_prob(", "def contrast_gaps(")
    part += extract("margin_dev.py", "def contrast_gaps(", "    return {").replace(
        "def contrast_gaps(", "def longer_gap("
    )
    part += """    return old + .25*(up+down-2*gap)


def contrast(model,kv,ids,first):
    # For low margins, estimate how much evidence came from the long context.
    top,idx=first.topk(2)
    gap=top[0]-top[1]
    if float(gap)>1.5:
        return None
    stop=torch.stack([stop_prob(model,kv,ids,z) for z in idx])
    # If both tokens likely complete the response, average the short views.
    # Otherwise use symmetric reweighting of attention to the earlier prefix.
    if float(stop.min())>.5:
        score=gap-.25*view_gaps(model,kv,ids,idx).mean()
    else:
        score=longer_gap(model,kv,ids,first)
    return int(idx[1]) if float(score)<0 else None


"""
    raw = raw[:a] + part + raw[b:]
    return raw


if __name__ == "__main__":
    name = sys.argv[1]
    assert name == "key196"
    dst = SUB / name
    dst.mkdir(exist_ok=True)
    assert not (HERE / "locked.json").exists()
    if len(sys.argv) == 2:
        (dst / "compress.py").write_text(build())
        shutil.copyfile(SUB / "replay195/assets.pt", dst / "assets.pt")
    else:
        lock = {k: digest(dst / k) for k in ("compress.py", "assets.pt")}
        print(lock)
        (HERE / (name + ".json")).write_text(json.dumps(lock, indent=2) + "\n")
