"""Assemble the selected codec. This build script is not part of the submission."""

import hashlib
import json
import shutil
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
SUB = HERE.parents[1] / "highrate" / "submissions"


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def build():
    source = SUB / "refine198"
    lock = json.loads((HERE.parent / "refine198/refine198.json").read_text())
    assert all(digest(source / f) == h for f, h in lock.items())
    cfg = json.loads((HERE / "release.json").read_text())
    assert cfg["direct"] == "prior" and cfg["delayed"] == "consistent"
    shifts = cfg["offset"]
    assert len(shifts) == 36 and all(len(row) == 8 for row in shifts)
    assert all(abs(x) < 0.801 for row in shifts for x in row)
    raw = (source / "compress.py").read_text()

    def once(a, b):
        nonlocal raw
        assert raw.count(a) == 1
        raw = raw.replace(a, b)

    once(
        "        self.groups = (16, 21)",
        """        self.groups = (16, 21)
        # Fixed marginal cost per KV head calibrated from teacher logit margins.
        self.params["delayed_delta"]=self.params["delta"]+self.params["delta"].new_tensor(
        """
        + repr(shifts)
        + ")",
    )
    once(
        "def select(self, scores, priority):",
        "def select(self, scores, priority, delayed):",
    )
    once(
        'scores *= self.params["delta"][:, :, None].exp()',
        'scores *= self.params["delayed_delta" if delayed else "delta"][:, :, None].exp()',
    )
    once(
        "self.select(scores, 0.5 + 0.1 * weight)",
        "self.select(scores, 0.5 + 0.1 * weight,weight<0.5)",
    )
    once(
        "        assert archive_size(packet) * 1851",
        "        packet=flatten_fields(packet)\n        assert archive_size(packet) * 1851",
    )
    once(
        "    def decompress(self, packet):",
        "    def decompress(self, packet):\n        packet=expand_fields(packet)",
    )
    packing = (HERE / "compact.py").read_text()
    raw += (
        "\n\n"
        + packing[
            packing.index("def flatten_fields(") : packing.index("def verify_pack(")
        ]
    )
    return raw


if __name__ == "__main__":
    name = sys.argv[1]
    assert name == "tangent199"
    dst = SUB / name
    dst.mkdir(exist_ok=True)
    assert not (HERE / "locked.json").exists()
    if len(sys.argv) == 2:
        (dst / "compress.py").write_text(build())
        assets = SUB / "refine198/assets.pt"
        assert (
            digest(assets) == json.loads((HERE / "release.json").read_bytes())["assets"]
        )
        shutil.copyfile(assets, dst / "assets.pt")
    else:
        lock = {k: digest(dst / k) for k in ("compress.py", "assets.pt")}
        print(lock)
        (HERE / (name + ".json")).write_text(json.dumps(lock, indent=2) + "\n")
