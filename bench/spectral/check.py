"""Check numerical equivalence of research and portable packets before holdout."""

import hashlib
import json
import os
import sys
from pathlib import Path

here = Path(__file__).resolve().parent
out = here / "results"
root = Path(os.environ["KV_WORK"]) / "spectral"
lock = json.loads((here / "freeze.json").read_text())
folder = here.parents[1] / "highrate/submissions/spectral"
assert all(
    hashlib.sha256((folder / name).read_bytes()).hexdigest() == d
    for name, d in lock.items()
)
selection = json.loads((out / "choice.json").read_text())


def load(job):
    return [
        r for i in range(16) for r in json.loads((root / job / f"{i}.json").read_text())
    ]


old = [r[selection["winner"]["method"]] for r in load(selection["job"])]
new = [r["standalone"] for r in load(sys.argv[1])]
assert len(old) == len(new) == 80
report = {
    "job": sys.argv[1],
    "n": len(old),
    "max_enc": max(r["enc"] for r in new),
    "min_ratio": min(r["ratio"] for r in new),
    "correct": sum(r["correct"] for r in new),
    "baseline": sum(r["base"] for r in new),
    "sha256": lock,
}
for key in ("size", "raw", "correct", "base"):
    report[key + "_mismatches"] = sum(
        a[key] != b[key] for a, b in zip(old, new, strict=True)
    )
for key in ("kl", "agree"):
    report[key + "_max_delta"] = max(
        abs(x - y)
        for a, b in zip(old, new, strict=True)
        for x, y in zip(a[key], b[key], strict=True)
    )
print(json.dumps(report, indent=2))
stress = json.loads((root / sys.argv[2] / "stress.json").read_text())
assert stress["sha256"] == lock
(out / "stress.json").write_text(json.dumps(stress, indent=2) + "\n")
(out / "parity.json").write_text(json.dumps(report, indent=2) + "\n")
assert all(v == 0 for k, v in report.items() if k.endswith("_mismatches"))
assert (
    report["min_ratio"] > 173.43
    and report["kl_max_delta"] < 1e-5
    and report["agree_max_delta"] == 0
)
