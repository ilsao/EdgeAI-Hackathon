"""Select once on the synthetic panel and package only generic fixed parameters."""

import json
import os
import sys
from pathlib import Path
from statistics import mean

import torch

here = Path(__file__).resolve().parent
assert not (here / "freeze.json").exists()
folder = Path(os.environ["KV_WORK"]) / "latent"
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
assert name != "control"


def load(job, key):
    return torch.load(folder / job / f"{key}.pt", weights_only=True, map_location="cpu")


def learn(job):
    return torch.stack([load(job, i)[-1] for i in range(16)]).mean(0).cuda()


gate = learn("1017676")
books = "1017822"
old = torch.load(
    here.parents[1] / "highrate/submissions/distill/assets.pt",
    weights_only=True,
    map_location="cpu",
)
width = 8 if name == "res8x8x7" else 12
assets = {
    "keys": load(books, f"k{width}"),
    "values": load(books, "v8"),
    "scale": load(books, "scale"),
    "sensitivity": old["sensitivity"],
    "delta": (old["delta"].cuda() + gate[:, :, 2]).cpu(),
    "gate": gate[:, :, 3:].contiguous().cpu(),
}
assets.update({k: load("1017599", k) for k in ("basis", "mean", "inverse")})
proj = load("1017800", "projection")
for key in ("axis", "step", "sigma"):
    assets[key] = proj[key][..., :256].contiguous().clone()
assets["rms"] = proj["rms"]
if name.startswith("tuned"):
    weights = learn("1017895")
    assets["adjust"] = (0.2 * (weights * float(name[5:])).tanh()).exp().cpu()
out = here.parents[1] / "highrate/submissions/latent"
out.mkdir(exist_ok=True)
torch.save(assets, out / "assets.pt")
print(name, (out / "assets.pt").stat().st_size)
assert (out / "assets.pt").stat().st_size <= 100 * 2**20
