"""Predeclared selection on synthetic development data. No test results are read."""

import json
import sys
from pathlib import Path

here = Path(__file__).resolve().parent
sys.path.insert(0, str(here.parent / "broad"))
from report import aggregate, root

assert not (here / "freeze.json").exists()
long = aggregate("1018767")
old = aggregate("1018503")["latent"]
short = aggregate("1018766")
rows = [
    r
    for i in range(16)
    for r in json.loads((root / "1018766" / f"{i}.json").read_text())
]
assert len(rows) == 80 and all(v["n"] == 32 for v in long.values())
for name, r in short.items():
    r["correct"] = sum(item[name]["correct"] for item in rows)
    r["base"] = sum(item[name]["base"] for item in rows)
    print(
        name,
        r["correct"],
        r["base"],
        r["kl"],
        long[name]["kl"] if name in long else None,
    )
eligible = [name for name in long if long[name]["kl"] < old["kl"]]
winner = min(eligible, key=lambda name: (-short[name]["correct"], long[name]["kl"]))
print("winner", winner)
out = here / "results"
out.mkdir(exist_ok=True)
(out / "choice.json").write_text(
    json.dumps(
        {"winner": winner, "long": long, "short": short, "latent": old}, indent=2
    )
    + "\n"
)
