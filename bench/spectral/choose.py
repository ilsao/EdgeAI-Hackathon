"""Select once on the synthetic panel and package only generic fixed parameters."""

import json
import os
import sys
from pathlib import Path
from statistics import mean

here = Path(__file__).resolve().parent
assert not (here / "freeze.json").exists()
folder = Path(os.environ["KV_WORK"]) / "spectral"
panel = folder / sys.argv[1]
data = [row for i in range(16) for row in json.loads((panel / f"{i}.json").read_text())]
assert len(data) == 80 and all(set(r) == set(data[0]) for r in data)


def avg(parts):
    return mean([*parts[:3], mean(parts[3:])])


ranking = []
for name in data[0]:
    vals = [row[name] for row in data]
    kl = mean(avg(v["kl"]) for v in vals)
    hits = sum(v["correct"] for v in vals)
    base = sum(v["base"] for v in vals)
    score = kl + 0.7 * (1 - hits / base)
    ranking.append(
        {
            "method": name,
            "kl": kl,
            "correct": hits,
            "baseline": base,
            "selection_score": score,
            "agreement": mean(avg(v["agree"]) for v in vals),
            "min_ratio": min(v["ratio"] for v in vals),
            "ratio": sum(v["raw"] for v in vals) / sum(v["size"] for v in vals),
            "max_enc": max(v["enc"] for v in vals),
        }
    )
ranking.sort(key=lambda r: (r["selection_score"], -r["agreement"]))
winner = next(r for r in ranking if r["min_ratio"] > 173.43)
print(json.dumps(ranking, indent=2))
results = here / "results"
results.mkdir(exist_ok=True)
(results / "choice.json").write_text(
    json.dumps({"job": sys.argv[1], "winner": winner, "ranking": ranking}, indent=2)
    + "\n"
)
name = winner["method"]
assert name != "latent"


from package import run

run()
