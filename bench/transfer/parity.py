"""Require identical prefixes, decisions and packet sizes before validation."""

import json
import os
import sys
from pathlib import Path

root = Path(os.environ["KV_WORK"]) / "transfer"
here = Path(__file__).resolve().parent
winner = json.loads((here / "results/selection.json").read_text())["ranking"][0]


def rows(job):
    return {
        r["id"]: r
        for i in range(16)
        for r in json.loads((root / job / f"{i}.json").read_text())
    }


original = rows(winner["job"])
standalone = rows(sys.argv[1])
assert len(original) == len(standalone) == 48
for j, r in original.items():
    other = standalone[j]
    assert r["sha"] == other["sha"] and r["base"] == other["base"]
    old = r["arms"][winner["name"]]
    new = other["arms"]["transfer"]
    assert old["bytes"] == new["bytes"] and old["pred"] == new["pred"]
stress = json.loads((root / sys.argv[2] / "stress.json").read_text())
assert stress["sha256"] == json.loads((here / "freeze.json").read_text())
(here / "results/stress.json").write_text(json.dumps(stress, indent=2) + "\n")
print("All 48 prefixes and packet sizes and all 144 responses match.")
