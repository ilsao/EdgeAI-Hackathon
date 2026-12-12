"""Format and hash the only export selected on the development panel before testing."""

import json
import os
import subprocess
from pathlib import Path

from build import ROOT, sha

HERE = Path(__file__).resolve().parent
folder = ROOT / "highrate/submissions/fit176"
program = folder / "compress.py"
ruff = Path(os.environ["KV_WORK"]) / "uv-cache/archive-v0/lmR6oL3KjgmbwysZ/bin/ruff"
assert {p.name for p in folder.iterdir()} == {"compress.py", "assets.pt"}
for command in ("format", "check"):
    subprocess.run([str(ruff), command, str(program)], check=True)
lock = {k: sha(folder / k) for k in ["compress.py", "assets.pt"]}
assert (
    lock["assets.pt"]
    == json.loads((HERE.parent / "project175/project175.json").read_bytes())[
        "assets.pt"
    ]
)
print(lock)
with (HERE / "fit176.json").open("x") as out:
    out.write(json.dumps(lock, indent=2) + "\n")
