"""Compare fresh synthetic probes and save the chosen activation statistics."""

import json
import os
import sys
from pathlib import Path
from statistics import mean

import torch

here = Path(__file__).resolve().parent
root = Path(os.environ["KV_WORK"]) / "distill"
folder = root / sys.argv[1]
rows = [r for i in range(16) for r in json.loads((folder / f"{i}.json").read_text())]
assert len(rows) == 48


def avg(x):
    return mean([*x[:3], mean(x[3:])])


ranking = []
for method in rows[0]:
    scores = [row[method] for row in rows]
    ranking.append(
        {
            "method": method,
            "kl": mean(avg(v["kl"]) for v in scores),
            "agreement": mean(avg(v["agree"]) for v in scores),
            "min_ratio": min(v["ratio"] for v in scores),
            "max_enc": max(v["enc"] for v in scores),
        }
    )
ranking.sort(key=lambda r: (r["kl"], -r["agreement"]))
winner = next(r for r in ranking if r["min_ratio"] > 173.43)
print(ranking, flush=True)
from types import SimpleNamespace

from variants import configure

config = configure(SimpleNamespace(priority=0.6, digits=2.5), winner["method"])
assets = torch.load(
    here.parents[1] / "highrate/submissions/transfer/assets.pt", weights_only=True
)
assets["delta"] = config.delta.cpu()
if hasattr(config, "factor"):
    assets["factor"] = config.factor.cpu()
out = root / os.environ["SLURM_ARRAY_JOB_ID"]
out.mkdir(exist_ok=True)
torch.save(assets, out / "assets.pt")
(here / "results").mkdir(exist_ok=True)
(here / "results/choice.json").write_text(
    json.dumps({"job": sys.argv[1], "winner": winner, "ranking": ranking}, indent=2)
    + "\n"
)
