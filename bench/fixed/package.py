"""Freeze one portable development candidate for a standalone, single-case comparison."""

import ast
import hashlib
import io
import json
import os
import sys
from pathlib import Path

import torch

here = Path(__file__).resolve().parent
work = Path(os.environ["KV_WORK"])
submissions = here.parents[1] / "highrate/submissions"
baseline = submissions / "blend"


def standalone():
    source = (baseline / "compress.py").read_text()
    # mask in the parent decoder has the 8 INT8 boundary positions forced on.
    # components reconstructs the original sparse mask for calibration.
    before = """            return calibrated(
                components(self, compressed, layers), layers, self.params["blend"]
            )"""
    after = """            mask[:,:,:4]=mask[:,:,-4:]=False
            features=decode_features(components(self,compressed,layers),mask)
            return candidate(features,layers,self.params["adapter"],self.params["blend"])"""
    assert before in source
    source = source.replace(before, after)
    source = source[: source.index("def calibrated(")]
    routines = (here / "adapter.py").read_text()
    tree = ast.parse(routines)
    methods = {
        node.name: ast.get_source_segment(routines, node)
        for node in tree.body
        if isinstance(node, ast.FunctionDef)
    }
    return (
        source
        + "\n\n".join(
            methods[k] for k in ("statistics", "candidate", "decode_features")
        )
        + "\n"
    )


def run(key):
    dest = submissions / "refined"
    assert key in ("p1.7", "a0.6", "a1", "a1.6")
    assert not (here.parent / "refined/freeze.json").exists()
    lock = json.loads((here.parent / "blend/freeze.json").read_text())
    assert all(
        hashlib.sha256((baseline / k).read_bytes()).hexdigest() == v
        for k, v in lock.items()
    )
    asset = torch.load(baseline / "assets.pt", weights_only=True)
    strength = float(key[1:])
    if key.startswith("a"):
        folder = work / "fixed" / "1019194"
        weights = torch.stack(
            [torch.load(folder / f"{i}.pt", weights_only=True)[-1] for i in range(16)]
        ).mean(0)
        asset["adapter"] = weights * strength
        text = standalone()
    else:
        asset["blend"] *= strength
        text = (baseline / "compress.py").read_text()
    ast.parse(text)
    buf = io.BytesIO()
    torch.save(asset, buf)
    raw = buf.getvalue()
    assert len(raw) <= 100 * 2**20 and len(text.encode()) <= 2**20
    dest.mkdir(exist_ok=True)
    (dest / "assets.pt").write_bytes(raw)
    (dest / "compress.py").write_text(text)
    print(key, len(raw), hashlib.sha256(raw).hexdigest())


if __name__ == "__main__":
    run(sys.argv[1])
