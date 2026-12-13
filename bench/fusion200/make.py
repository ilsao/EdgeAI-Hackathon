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
    assert cfg["direct"] == "prior" and cfg["delayed"] == "fold"
    raw = (source / "compress.py").read_text()

    def once(a, b):
        nonlocal raw
        assert raw.count(a) == 1
        raw = raw.replace(a, b)

    start = raw.index("            cov = collect(restored, kv, probes)")
    end = raw.index("            heads, off,", start)
    raw = (
        raw[:start]
        + """            echoes=readbacks(self,kv,ids)
            # The decoder can make this prediction before applying any local factors.
            pred=cross_layers(self,payload,restored,transfer_weights(self.params))
            choices=transfer_tests(kv,restored,pred,probes,echoes)
            corrected=insert(restored,pred,choices)
            del pred,restored
            # Refit on the remaining attention error, using the corrected Key distribution.
            cov=collect(corrected,kv,probes)+collect(corrected,kv,echoes)
            del corrected,echoes
"""
        + raw[end:]
    )
    start = raw.index("            live = apply(restored, block")
    end = raw.index("        wire = compact_wire", start)
    raw = raw[:start] + "            del cov\n" + raw[end:]
    once("        layers = apply(layers, packet[1], 1.0)\n", "")
    once(
        "        return insert(layers, pred, choice)",
        "        return apply(insert(layers,pred,choice),packet[1],1.)",
    )
    once(
        "        assert archive_size(packet) * 1851",
        "        packet=flatten_fields(packet)\n        assert archive_size(packet) * 1851",
    )
    once(
        "    def decompress(self, packet):",
        "    def decompress(self, packet):\n        packet=expand_fields(packet)",
    )
    packing = (HERE.parent / "tangent199/compact.py").read_text()
    raw += (
        "\n\n"
        + packing[
            packing.index("def flatten_fields(") : packing.index("def verify_pack(")
        ]
    )
    return raw


if __name__ == "__main__":
    name = sys.argv[1]
    assert name == "fusion200"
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
