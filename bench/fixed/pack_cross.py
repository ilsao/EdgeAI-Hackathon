"""Package a joint channel rotation only after passing the locked KL and TV check."""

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
    base = stats["values"][stats["control"]]
    new = stats["values"][winner]
    assert new["weighted"] <= 0.98 * base["weighted"] and new["tv"] <= base["tv"]
    lock = json.loads((here.parent / "channelwise" / "freeze.json").read_text())
    root = here.parents[1] / "highrate/submissions"
    source = root / "channelwise"
    assert all(
        hashlib.sha256((source / n).read_bytes()).hexdigest() == v
        for n, v in lock.items()
    )
    params = torch.load(source / "assets.pt", weights_only=True)
    folder = Path(os.environ["KV_WORK"]) / "fixed" / training
    params.update(torch.load(folder / "cross.pt", weights_only=True))
    add = (here / "cross.py").read_text()
    methods = {
        node.name: ast.get_source_segment(add, node)
        for node in ast.parse(add).body
        if isinstance(node, ast.FunctionDef)
    }
    code = (source / "compress.py").read_text()
    before = """            return channels(
                channel_parts(adjusted, mask), adjusted, self.params["channels"]
            )"""
    after = f"""            refined = channels(
                channel_parts(adjusted, mask), adjusted, self.params["channels"]
            )
            return cross_adjust(channel_parts(refined,mask),refined,self.params["cross_left"]*{float(winner)},self.params["cross_right"])"""
    assert code.count(before) == 1
    code = (
        code.replace(before, after)
        + "\n\n"
        + "\n\n".join(methods[name] for name in ("cross_adjust",))
        + "\n"
    )
    ast.parse(code)
    target = root / "cross"
    assert not (here.parent / "cross" / "freeze.json").exists()
    target.mkdir(exist_ok=True)
    (target / "compress.py").write_text(code)
    torch.save(params, target / "assets.pt")
    print("chosen", winner, (target / "assets.pt").stat().st_size)


if __name__ == "__main__":
    run(*sys.argv[1:])
