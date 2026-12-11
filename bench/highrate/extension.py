"""Pre-register a narrow, higher-rate follow-up and preserve the original candidate packages."""
import hashlib
import json
import os
import shutil
import sys
from pathlib import Path

import torch

from report import ROOT, DEST, OUT, load, summary
from paths import VARIANTS

ARMS = {"pluspq_124": .124, "pluspq_120": .12, "pluspq_115": .115}
BASE = "pluspq_130"


def write_json(path, data):
    path.write_text(json.dumps(data, indent=2))


def build():
    for name, keep in ARMS.items():
        source = VARIANTS / BASE
        dest = VARIANTS / name
        dest.mkdir(exist_ok=True)
        shutil.copyfile(source/"compress.py", dest/"compress.py")
        weights = torch.load(source/"assets.pt", weights_only=True)
        weights["config"]["keep"] = keep
        torch.save(weights, dest/"assets.pt")
    manifest = {"stage": "dev", "arms": list(ARMS)}
    write_json(OUT/"extension.json", manifest)
    write_json(DEST/"extension-config.json", manifest)
    write_json(DEST/"extension-selection.json", {
        "development": "max ratio with Performance >=98, else >=95, with maximum <60s; else max Performance",
        "control": BASE, "target": "60.76x", "confirm_seed": 213259,
        "keep": ARMS, "original_three_roles": "unchanged"})


def freeze(job):
    rows = load(job)
    stats = {name: summary(rows, name) for name in ARMS}
    within_time = [n for n,d in stats.items() if d["worst"] < 60]
    eligible = ([n for n in within_time if stats[n]["perf"] >= 98]
                or [n for n in within_time if stats[n]["perf"] >= 95])
    name = max(eligible,key=lambda n: stats[n]["ratio"]) if eligible else max(stats,key=lambda n: stats[n]["perf"])
    cfg = {"stage": "holdout", "manifest": "confirm-set.json", "arms": [BASE, name]}
    write_json(OUT/"final-extension.json", cfg)
    write_json(DEST/"extension-frozen.json", cfg)
    dest = ROOT/"highrate/candidates/extreme_v2"
    dest.mkdir(parents=True, exist_ok=True)
    hashes = {}
    for f in ("compress.py", "assets.pt"):
        shutil.copyfile(VARIANTS / name/f, dest/f)
        hashes[f] = hashlib.sha256((dest/f).read_bytes()).hexdigest()
    write_json(DEST/"extension-hashes.json", {"arm":name, **hashes})
    print(name, stats[name])


if __name__ == "__main__":
    if sys.argv[1]=="build": build()
    else: freeze(sys.argv[2])
