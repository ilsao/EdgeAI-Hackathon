"""Record the complete two-file submission before any holdout access."""

import ast
import hashlib
import json
import os
from pathlib import Path

here = Path(__file__).resolve().parent
if os.getenv("KV_PROFILE") in {
    "distill",
    "latent",
    "spectral",
    "broad",
    "broad100",
    "blend",
    "blend100",
    "refined",
    "channelwise",
    "contextual",
    "cross",
}:
    here = here.parent / os.environ["KV_PROFILE"]
submission = here.parents[1] / "highrate/submissions" / here.name
limits = {"compress.py": 2**20, "assets.pt": 100 * 2**20}
assert {p.name for p in submission.iterdir() if p.is_file()} == set(limits)
for name, limit in limits.items():
    assert (submission / name).stat().st_size <= limit
tree = ast.parse((submission / "compress.py").read_text(encoding="utf-8"))
for node in ast.walk(tree):
    if isinstance(node, ast.ImportFrom):
        assert node.level == 0 and node.module in {
            "contextlib",
            "pathlib",
            "transformers",
        }
    if isinstance(node, ast.Import):
        assert {entry.name for entry in node.names} <= {"numpy", "torch", "zlib"}
    if isinstance(node, ast.Name):
        assert node.id not in {"__import__", "exec", "eval", "importlib"}
lock = {
    name: hashlib.sha256((submission / name).read_bytes()).hexdigest()
    for name in limits
}
dest = here / "freeze.json"
if dest.exists():
    assert lock == json.loads(dest.read_text())
else:
    dest.write_text(json.dumps(lock, indent=2) + "\n")
print(lock)
