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

    raw = read("focus188")

    def src(path):
        return (HERE / (path + ".py")).read_text()

    raw = raw.replace(
        span(raw, "def choose_direct(", "def ans_tables("),
        span(src("cascade"), "def replay_state(", "def install("),
    )
    raw = raw.replace(
        "def add_delta(layers, block, alpha=1.0):\n",
        "def add_delta(layers, block, alpha=1.0):\n    if block is not None and len(block)==2:\n        return add_delta(add_delta(layers,block[0],alpha),block[1],alpha)\n",
    )
    for fn in ["block_pack", "block_unpack"]:
        header = f"def {fn}(block):\n"
        raw = raw.replace(
            header,
            header
            + f"    if block is not None and len(block)==2:\n        return tuple({fn}(x) for x in block)\n",
        )
    # The new lossless coding has no impact on the available correction space.
    raw += (
        "\n"
        + src("compact").split("import torch", 1)[1]
        + "\n"
        + (HERE / "wire.inc").read_text()
    )
    raw = raw.replace(
        "        packet = wire, block, direct",
        "        packet = compact_wire(wire,payload), block, direct",
    )
    raw = raw.replace(
        "    coded, x = pair",
        "    if len(pair)==4:\n        return nibble_decode(pair,shape)\n    coded, x = pair",
    )
    raw = raw.replace(
        "    if len(ans) == 2:",
        "    shift, scale = offset\n    offset = plain_bytes(shift,torch.int8,(36,8,128)),scale\n    if len(ans) == 2:",
    )
    assert "plain_bytes(shift" in raw
    # The 128 bytes of factor codes per direction also have nonuniform nibble histograms.
    raw = raw.replace(
        "            block = lowrank(cov, room, 2.0)",
        "            heads, off, (code, scales) = lowrank(cov, room, 2.0)\n            block = heads, off, (best_compress(code) if code.numel() else (False, code), scales)",
    )
    raw = raw.replace(
        "    h, off, (code, s) = block",
        "    h, off, (code, s) = block\n    code = plain_bytes(code,torch.uint8,(len(h), 2, 64))",
    )
    selected = json.loads((HERE / "selection.json").read_bytes())["delayed"]
    assert selected in ("equal", "paired", "student", "damped")
    if selected == "equal":
        raw += (
            "\n"
            + span(src("replicate"), "def quotes(", "def query_logits(")
            + span(src("augment"), "def readbacks(", "def variants(")
        )
        extra = "cov = cov + collect(restored,kv,readbacks(self,kv,ids))"
    else:
        raw += "\n" + span(src("bridge"), "def challenges(", "def variants(")
        extra = (
            "fixed, shifted = bridge(self,kv,restored,ids)\n            cov = cov + "
            + {
                "paired": "fixed",
                "student": "shifted",
                "damped": "0.5*shifted+0.5*fixed",
            }[selected]
        )
        if selected == "damped":
            raw = raw.replace(
                "apply(layers, packet[1], 1.0)", "apply(layers, packet[1], 0.65)"
            )
    raw = raw.replace(
        "            heads, off, (code, scales) = lowrank(cov,",
        "            "
        + extra
        + "\n            heads, off, (code, scales) = lowrank(cov,",
    )
    assert extra in raw and "heads, off, (code, scales) = lowrank(cov," in raw
    return raw


if __name__ == "__main__":
    name = sys.argv[1]
    assert name == "sentry192"
    dst = SUB / name
    dst.mkdir(exist_ok=True)
    assert not (HERE / "locked.json").exists()
    if len(sys.argv) == 2:
        (dst / "compress.py").write_text(build())
        shutil.copyfile(SUB / "focus188/assets.pt", dst / "assets.pt")
    else:
        lock = {k: digest(dst / k) for k in ("compress.py", "assets.pt")}
        print(lock)
        (HERE / (name + ".json")).write_text(json.dumps(lock, indent=2) + "\n")
