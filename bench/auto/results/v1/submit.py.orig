"""Freeze an immutable experiment, then atomically drop it into the shared inbox."""

import argparse
import ast
import re
import subprocess
from pathlib import Path

from policy import WEIGHT
from poolio import HERE, POOL, REPO, freeze, make_dirs, read, sha, write


def submit(root, name, category, expected, sigma, novelty, control=False):
    if not re.fullmatch("[a-z][a-z0-9_]{0,40}", name):
        raise ValueError("invalid name")
    if category not in WEIGHT:
        raise ValueError("category")
    code = root / "candidate.py"
    protocol = root / "protocol.md"
    source = code.read_bytes()
    tree = ast.parse(source)
    arms = next(
        ast.literal_eval(x.value)
        for x in tree.body
        if isinstance(x, ast.Assign)
        and isinstance(x.targets[0], ast.Name)
        and x.targets[0].id == "ARMS"
    )
    assert (
        len(set(arms)) == len(arms)
        and arms
        and all(re.fullmatch("[a-z0-9_]+", a) for a in arms)
    )
    for x in ast.walk(tree):
        if isinstance(x, ast.Import):
            assert all(a.name in ("torch", "numpy", "zlib", "io") for a in x.names)
        assert not isinstance(x, ast.ImportFrom)
    plan = read(POOL / "plan.json")
    commit = subprocess.check_output(
        ["git", "-C", str(root), "rev-parse", "HEAD"], text=True
    ).strip()
    paths = [
        *HERE.glob("*.py"),
        HERE / "pool.sh",
        HERE.parent / "latent203/base_store.py",
        HERE.parent / "tangent199/compact.py",
        HERE.parent / "fixed/dev.json",
        HERE.parent / "fusion200/training.json",
        HERE.parent / "guard191/transfer_dev.py",
        HERE.parent / "fusion200/formats.py",
        HERE.parent / "transfer/frozen.py",
        HERE.parent / "redistribute185/real185.py",
        HERE.parent / "fit176/panel176.py",
    ]
    cfg = {
        "name": name,
        "category": category,
        "arms": arms,
        "code": sha(code),
        "protocol": sha(protocol),
        "commit": commit,
        "expected": expected,
        "sigma": sigma,
        "novelty": novelty,
        "control": control,
        "plan": plan["sha"],
        "version": plan["version"],
        "files": {str(p.relative_to(REPO)): sha(p) for p in paths},
    }
    cfg["hash"] = freeze(cfg)
    bundle = POOL / "bundles" / cfg["hash"]
    bundle.mkdir(parents=True, exist_ok=True)
    request = POOL / "inbox" / (name + ".json")
    if request.exists():
        if read(request)["hash"] == cfg["hash"]:
            return
        raise FileExistsError("use a new name for a changed experiment")
    for src in (code, protocol):
        (bundle / src.name).write_bytes(src.read_bytes())
        assert sha(bundle / src.name) == cfg["code" if src == code else "protocol"]
    write(bundle / "manifest.json", cfg)
    write(request, cfg)
    print(name, cfg["hash"], arms)


if __name__ == "__main__":
    make_dirs()
    p = argparse.ArgumentParser()
    p.add_argument("folder", type=Path)
    p.add_argument("name")
    p.add_argument("category", choices=WEIGHT)
    p.add_argument("--expected", type=float, default=0.2)
    p.add_argument("--sigma", type=float, default=0.7)
    p.add_argument("--novelty", type=float, default=0.5)
    p.add_argument("--control", action="store_true")
    a = p.parse_args()
    submit(a.folder, a.name, a.category, a.expected, a.sigma, a.novelty, a.control)
