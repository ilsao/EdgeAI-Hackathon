"""Package the sole channel correction selected by development-set divergence."""

import ast
import hashlib
import json
import os
import sys
from pathlib import Path

import torch

here = Path(__file__).resolve().parent


def run(training, comparison):
    stats = json.loads((here / "results" / f"divergence-{comparison}.json").read_text())
    winner = stats["choice"]
    assert (
        winner != "refined"
        and stats["values"][winner]["weighted"] < stats["values"]["refined"]["weighted"]
    )
    lock = json.loads((here.parent / "refined" / "freeze.json").read_text())
    root = here.parents[1] / "highrate/submissions"
    source = root / "refined"
    assert all(
        hashlib.sha256((source / n).read_bytes()).hexdigest() == v
        for n, v in lock.items()
    )
    params = torch.load(source / "assets.pt", weights_only=True)
    folder = Path(os.environ["KV_WORK"]) / "fixed" / training
    w = torch.stack(
        [torch.load(folder / f"{i}.pt", weights_only=True)[-1] for i in range(16)]
    ).mean(0)
    params["channels"] = w * float(winner)
    add = (here / "channels.py").read_text()
    methods = {
        node.name: ast.get_source_segment(add, node)
        for node in ast.parse(add).body
        if isinstance(node, ast.FunctionDef)
    }
    code = (source / "compress.py").read_text()
    before = """            return candidate(
                features, layers, self.params["adapter"], self.params["blend"]
            )"""
    after = """            adjusted = candidate(
                features, layers, self.params["adapter"], self.params["blend"]
            )
            return channels(channel_parts(adjusted,mask), adjusted, self.params["channels"])"""
    assert code.count(before) == 1
    code = (
        code.replace(before, after)
        + "\n\n"
        + "\n\n".join(methods[name] for name in ("channel_parts", "channels"))
        + "\n"
    )
    ast.parse(code)
    target = root / "channelwise"
    assert not (here.parent / "channelwise" / "freeze.json").exists()
    target.mkdir(exist_ok=True)
    (target / "compress.py").write_text(code)
    torch.save(params, target / "assets.pt")
    print("chosen", winner, (target / "assets.pt").stat().st_size)


if __name__ == "__main__":
    run(*sys.argv[1:])
