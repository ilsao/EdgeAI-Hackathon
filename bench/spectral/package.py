"""Materialize only the data-independent parameters for each eligible experiment."""

import io
import json
import os
import sys
from pathlib import Path

import torch

here = Path(__file__).resolve().parent
sys.path.insert(0, str(here.parent))
from alternatives import make
from evaluate import codec
from posterior import packed_axis

root = Path(os.environ["KV_WORK"])
results = here / "results"
previous = here.parents[1] / "highrate/submissions/latent"
target = previous.parent / "spectral"


def package(name):
    candidate = make(codec(previous / "compress.py", 1, None, None), name)
    params = {
        k: v.contiguous().cpu().clone()
        for k, v in candidate.params.items()
        if k not in {"map", "extra"}
    }
    proj = torch.load(root / "latent" / "1017800" / "projection.pt", weights_only=True)
    for k in ("axis", "step"):
        params[k] = proj[k][..., : candidate.dim].contiguous().clone()
    if name.startswith("narrow"):
        params["packed"], params["extra_step"] = packed_axis(proj)
    buf = io.BytesIO()
    torch.save(params, buf)
    return buf.getvalue(), {
        "dim": candidate.dim,
        "ratio": candidate.ratio,
        "groups": candidate.groups,
        "gain": candidate.gain,
        "method": name,
    }


def run():
    if sys.argv[1] == "sizes":
        sizes = {name: len(package(name)[0]) for name in sys.argv[2:]}
        print(sizes)
        results.mkdir(exist_ok=True)
        (results / "sizes.json").write_text(json.dumps(sizes, indent=2) + "\n")
        return
    assert not (here / "freeze.json").exists()
    name = json.loads((results / "choice.json").read_text())["winner"]["method"]
    assert name != "latent"
    blob, config = package(name)
    assert len(blob) <= 100 * 2**20
    target.mkdir(exist_ok=True)
    (target / "assets.pt").write_bytes(blob)
    print(name, len(blob), config)
    from assemble import generate

    generate(config)


if __name__ == "__main__":
    run()
