"""Check the frozen independent package on the same synthetic diagnostic as selection."""

import json
import os
import sys
from pathlib import Path

here = Path(__file__).resolve().parent
out = here / "results"
root = Path(os.environ["KV_WORK"]) / "distill"
meta = json.loads((out / "choice.json").read_text())
original = meta["winner"]["method"]


def rows(job):
    return [
        r for i in range(16) for r in json.loads((root / job / f"{i}.json").read_text())
    ]


old = rows(meta["job"])
new = rows(sys.argv[1])
assert len(new) == len(old) == 48
differences = []
for baseline, candidate in zip(old, new, strict=True):
    ref = baseline[original]
    cand = candidate["standalone"]
    assert cand["ratio"] > 173.43
    differences.append(abs(cand["ratio"] - ref["ratio"]))
report = {
    "job": sys.argv[1],
    "max_ratio_difference": max(differences),
    "max_enc": max(r["standalone"]["enc"] for r in new),
    "min_ratio": min(r["standalone"]["ratio"] for r in new),
}
for field in ["kl", "agree"]:
    report[field + "_max_abs_diff"] = max(
        abs(x - y)
        for ref, cand in zip(old, new, strict=True)
        for x, y in zip(ref[original][field], cand["standalone"][field], strict=True)
    )
print(report)
stress = json.loads((root / sys.argv[2] / "stress.json").read_text())
assert stress["sha256"] == json.loads((here / "freeze.json").read_text())
(out / "stress.json").write_text(json.dumps(stress, indent=2) + "\n")
(out / "parity.json").write_text(json.dumps(report, indent=2) + "\n")
assert (
    max(differences) < 1e-6
    and report["kl_max_abs_diff"] < 1e-5
    and report["agree_max_abs_diff"] == 0.0
)
