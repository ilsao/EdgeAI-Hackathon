"""Run the strict 128 delayed cases with the pinned codec, including paired BF16."""

import hashlib
import json
import sys
from pathlib import Path

root = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(root / "bench/ruler"))
import evaluate_ruler as ev
from evaluate import codec
from protocol import HERE, LOCK, REV, STORE, sha

phase, name = sys.argv[1:]
folder = STORE / "1019984"
submission = root / "highrate/submissions" / name
data = (folder / "plan.json").read_bytes()
assert data == (HERE / "results/plan.json").read_bytes()
config = json.loads(data)
assert config["lock"] == LOCK and config["revision"] == REV
rows = [r for r in config["rows"] if r["shard"] == ev.SHARD]
assert len(rows) == 8
actual = {k: hashlib.sha256((submission / k).read_bytes()).hexdigest() for k in LOCK}
assert actual == json.loads((Path(__file__).parent / (name + ".json")).read_text())

if phase == "grade":
    ev.grade(rows, sha(data))
    path = STORE / ev.JOB / f"{ev.SHARD}.json"
    scores = json.loads(path.read_bytes())
    scores["lock"] = actual
    assert all(
        x["raw"] >= 174 * x["size"] and x["seconds"] < 60 for x in scores["rows"]
    )
    path.write_text(json.dumps(scores))
else:
    assert phase in ("encode", "decode")
    ev.KVCompressor = lambda model, tok: codec(
        submission / "compress.py", 1, model, tok
    )
    ev.compute(folder, rows, phase == "encode")
