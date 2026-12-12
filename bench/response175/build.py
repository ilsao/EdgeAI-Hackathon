"""Reproducible standalone package. No dataset access in the submission."""

import hashlib
import json
import os
from pathlib import Path
from textwrap import indent

import torch

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
BASE = ROOT / "highrate/submissions/balanced174"
DATA = Path(os.environ["KV_WORK"]) / "response175"


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def between(s, a, b):
    return s[s.index(a) : s.index(b, s.index(a) + 1)]


def read(name):
    return (HERE / name).read_text()


def source():
    base = (BASE / "compress.py").read_text()
    code = base[: base.index("    # Probe a short")]
    code = code.replace("priority = 0.6", "priority = 0.5")
    code = code.replace(
        "synthetic text and Python source.",
        "synthetic text, source code and RACE train.",
    )
    code += read("encode.inc") + "\n"
    code += between(base, "    def detail(", "    def allocate")
    alloc = read("dev_variants175.py").split("\ndef allocate(", 1)[1]
    alloc = "def allocate(" + alloc
    alloc = alloc.replace("side, residual, stats):", "side, residual, stats, budget):")
    alloc = alloc.replace("self.budget", "budget").replace(
        "// 175 - 1024", "* 10 // 1752 - 1024"
    )
    code += indent(alloc, "    ") + "\n\n"
    decoder = base[base.index("    @torch.inference_mode()\n    def decompress") :]
    code += decoder.replace(
        "        return layers\n\n    def unpack",
        "        return self.affine(layers)\n\n    def unpack",
    )
    causal = read("causal.py")
    causal = between(causal, "def measure(", "def modify(")
    causal = causal.replace("confidence = []", "").replace(
        "confidence.append(p.amax().item())", ""
    )
    causal = causal.replace("obs, confidence", "obs, width")
    code += "\n\n" + causal
    broad = read("probes.py")
    code += between(broad, "def queries(", "def teacher(")
    code += read("future.inc") + "\n\n"
    affine = read("affine.py")
    code += affine[affine.index("def stats(") :]
    return code


def build(name, epoch, ks, vs):
    root = ROOT / "highrate/submissions" / name
    root.mkdir(exist_ok=False)
    for k, h in json.loads(
        (HERE.parent / "rate174/balanced174.json").read_bytes()
    ).items():
        assert sha(BASE / k) == h
    text = source()
    (root / "compress.py").write_text(text)
    data = torch.load(BASE / "assets.pt", weights_only=True, map_location="cpu")
    stages = torch.load(DATA / "1021656/coef.pt", weights_only=True)
    coef = stages[epoch] if epoch >= 0 else (stages[0] + stages[-1]) * 0.5
    data["affine"] = coef * torch.tensor([ks, vs]).view(1, 2, 1, 1, 1)
    assert torch.isfinite(data["affine"]).all()
    torch.save(data, root / "assets.pt")
    print("Built", name, epoch, ks, vs)


if __name__ == "__main__":
    import sys

    build(sys.argv[1], int(sys.argv[2]), float(sys.argv[3]), float(sys.argv[4]))
