"""Rebuild the response-aware submission. Calibration taken only from the two dev panels."""

import json
import sys
from pathlib import Path

import torch
from build import DATA, ROOT, sha
from checkdev import check
from select175 import choices

HERE = Path(__file__).resolve().parent
SELECTION = "1021817"
DIRECT = "1021907"
AFF = "1021864"


def replace_once(src, a, b):
    assert src.count(a) == 1, a
    return src.replace(a, b)


def build(config):
    old, _ = check("response175")
    new = ROOT / "highrate/submissions" / config["version"]
    method = json.loads((HERE / "results" / f"{SELECTION}.json").read_bytes())["best"]
    data = torch.load(old / "assets.pt", weights_only=True, map_location="cpu")
    data["affine"] = choices()[method]
    data["demand"] = torch.load(DATA / AFF / "demand.pt", weights_only=True)
    assert data["demand"].numel() == 3457 and torch.isfinite(data["demand"]).all()
    src = (old / "compress.py").read_text()
    sig = (HERE / "affinity.py").read_text()
    src += "\n\n" + sig[sig.index("def signature(") :]
    src = replace_once(src, "    priority = 0.5\n", "")
    src = replace_once(src, "    error = 0.35\n", "")
    src = replace_once(
        src, "def select(self, scores):", "def select(self, scores, priority):"
    )
    src = src.replace("self.priority", "priority")
    src = replace_once(
        src,
        "side, residual, stats, budget):",
        "side, residual, stats, budget, weight):",
    )
    src = replace_once(src, "*state, peaks, budget)", "*state, peaks, budget, weight)")
    src = replace_once(
        src, "rank = self.select(scores)", "rank = self.select(scores,0.5 + 0.1*weight)"
    )
    src = replace_once(src, ".pow(self.error)", ".pow(0.35 + 0.65*weight)")
    start = src.index("        body = peaks")
    end = src.index("        if weight < 1:", start)
    src = src[:start] + (HERE / "policy.inc").read_text() + "\n" + src[end:]
    src = src.replace(
        "peaks, observations, width = measure", "peaks, observations, _width = measure"
    )
    src = replace_once(
        src,
        "solve(fit(work, observations), 0.001)",
        f"solve(fit(work, observations), {float(config['ridge'])})",
    )
    if config["attenuate"]:
        src = replace_once(
            src,
            "        return core, (shift.cpu(), scale.cpu())",
            "        return core, (shift.cpu(), scale.cpu(),float(weight))",
        )
        src = replace_once(
            src, "shift, scale = adjust", "shift, scale, weight = adjust"
        )
        assert src.count("self.affine(layers)") == 2
        src = src.replace("self.affine(layers)", "self.affine(layers,weight)")
        src = replace_once(
            src, "def affine(self, layers):", "def affine(self, layers,weight):"
        )
        src = replace_once(
            src,
            'stats(layers), self.params["affine"]',
            'stats(layers), self.params["affine"]*(1-weight)',
        )
    new.mkdir(exist_ok=False)
    (new / "compress.py").write_text(src)
    torch.save(data, new / "assets.pt")
    print(config, method, "written", new)


def seal(config):
    name = config["version"]
    folder, lock = check(name)
    assert {p.name for p in folder.iterdir()} == set(lock)
    method = json.loads((HERE / "results" / f"{SELECTION}.json").read_bytes())["best"]
    asset = torch.load(folder / "assets.pt", map_location="cpu", weights_only=True)
    assert torch.equal(asset["affine"], choices()[method])
    assert torch.equal(
        asset["demand"], torch.load(DATA / AFF / "demand.pt", weights_only=True)
    )
    test = HERE / "results" / (name + "-verify.json")
    verify = json.loads(test.read_bytes())
    assert verify["hashes"] == lock and len(verify["cases"]) == 7
    assert (
        min(x["ratio"] for x in verify["cases"]) >= 175
        and max(x["total"] for x in verify["cases"]) < 60
    )
    files = [
        "select175.py",
        "direct.py",
        "afftrain.py",
        "policy.inc",
        "route.json",
        "route.py",
        "validation.py",
        "external.py",
        "../fresh174/trial.py",
        "../fresh174/report.py",
        "long.py",
    ]
    files.extend("results/" + job + ".json" for job in (SELECTION, AFF, DIRECT))
    meta = {
        "selection_job": SELECTION,
        "direct": DIRECT,
        "affinity": AFF,
        "method": method,
        "version": name,
        "sha256": lock,
        "verification_job": verify["job"],
        "files": {p: sha(HERE / p) for p in files},
    }
    with (HERE / "locked.json").open("x") as f:
        f.write(json.dumps(meta, indent=2) + "\n")
    print("locked", name, lock)


if __name__ == "__main__":
    config = json.loads((HERE / "route.json").read_bytes())
    if sys.argv[1] == "lock":
        seal(config)
    else:
        build(config)
