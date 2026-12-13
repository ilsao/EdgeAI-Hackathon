"""Assemble one portable Python file with no external dependency beyond the contest API."""

import hashlib
import json
import shutil
import sys
from pathlib import Path

from stream import interleave

HERE = Path(__file__).resolve().parent
SUB = HERE.parents[1] / "highrate" / "submissions"


def digest(file):
    return hashlib.sha256(file.read_bytes()).hexdigest()


def build(config=None):
    def read(name):
        path = SUB / name
        lock = json.loads((HERE.parent / name / (name + ".json")).read_bytes())
        assert all(digest(path / k) == v for k, v in lock.items())
        return (path / "compress.py").read_text()

    def span(s, left, right):
        return s[s.index(left) : s.index(right, s.index(left) + 1)]

    raw = read("detail194")
    cfg = config or json.loads((HERE / "release.json").read_text())

    def src(path):
        return (HERE / (path + ".py")).read_text()

    if cfg["stream"]:
        raw = interleave(raw)
    if cfg["multi"]:
        s = src("multi_dev")
        raw = raw[: raw.index("def contrast(")]
        raw += span(src("views_dev"), "def view_gaps(", "def evidence(")
        raw += span(s, "def multi_contrast(", "@torch.inference_mode()").replace(
            "def multi_contrast(", "def contrast("
        )
    assert cfg["delayed"] == "equal"
    if cfg["head"]:
        assert cfg["gradient"] == "matched"
        grad = src("matched")
        raw += "\n" + span(grad, "@torch.inference_mode(False)", "if __name__")
        raw += "\n" + span(src("head_dev"), "def head_pack(", "class Identity:")
        raw = raw.replace(
            "        block = None\n        if direct:",
            "        block = None\n        head = None\n        if direct:",
        )
        raw = raw.replace(
            "                correction, _ = choose_direct(",
            "                alternate=contrast(self.model,kv,ids,teacher[1])\n                correction, best = choose_direct(",
        )
        raw = raw.replace(
            "                    contrast(self.model, kv, ids, teacher[1]),",
            "                    alternate,",
        )
        raw = raw.replace(
            "                block = block_pack(correction)",
            """                block = block_pack(correction)
                if alternate is None and 0 <= best < len(tokens[1]):
                    head=head_refine(self.model,restored,tokens,teacher[0],correction,best)""",
        )
        raw = raw.replace(
            "        assert archive_size(packet)",
            """        if head is not None:
            packet=(*packet,head)
        assert archive_size(packet)""",
        )
        raw = raw.replace(
            "        if packet[1] is None:\n            return layers\n        if packet[2]:\n            return add_delta(layers, block_unpack(packet[1]))",
            """        if packet[2]:
            layers=add_delta(layers,block_unpack(packet[1]))
            return head_apply(layers,packet[3]) if len(packet)==4 else layers
        if packet[1] is None:
            return layers""",
        )
        assert (
            "alternate=contrast" in raw
            and "return head_apply" in raw
            and "head=head_refine" in raw
        )
    return raw


if __name__ == "__main__":
    name = sys.argv[1]
    assert name == "replay195"
    dst = SUB / name
    dst.mkdir(exist_ok=True)
    assert not (HERE / "locked.json").exists()
    if len(sys.argv) == 2:
        (dst / "compress.py").write_text(build())
        shutil.copyfile(SUB / "detail194/assets.pt", dst / "assets.pt")
    else:
        lock = {k: digest(dst / k) for k in ("compress.py", "assets.pt")}
        print(lock)
        (HERE / (name + ".json")).write_text(json.dumps(lock, indent=2) + "\n")
