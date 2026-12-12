"""Promote one reproducible parameter choice. No validation score is an input."""

import json
import shutil
import sys
from pathlib import Path

import torch
from build import ROOT, sha
from checkdev import check
from select175 import choices

HERE = Path(__file__).resolve().parent


def select(job):
    result = json.loads((HERE / "results" / f"{job}.json").read_bytes())
    assert result["dev"] == 240 and result["race"] == 1200
    return result["best"]


def promote(job):
    base, lock = check("response175")
    method = select(job)
    coef = choices()[method]
    asset = torch.load(base / "assets.pt", weights_only=True, map_location="cpu")
    if method == "response175":
        assert torch.equal(asset["affine"], coef)
        print("selected", method, lock)
        return
    out = ROOT / "highrate/submissions/refit175"
    out.mkdir(exist_ok=False)
    asset["affine"] = coef
    assert torch.isfinite(coef).all()
    shutil.copyfile(base / "compress.py", out / "compress.py")
    torch.save(asset, out / "assets.pt")
    assert sha(base / "compress.py") == sha(out / "compress.py")
    locked = {key: sha(out / key) for key in lock}
    with (HERE / "refit175.json").open("x") as f:
        f.write(json.dumps(locked, indent=2) + "\n")
    print("selected", method, "refit175", locked)


def lock_version(job):
    method = select(job)
    name = "response175" if method == "response175" else "refit175"
    folder, lock = check(name)
    assert {p.name for p in folder.iterdir()} == set(lock)
    coef = torch.load(folder / "assets.pt", map_location="cpu", weights_only=True)[
        "affine"
    ]
    assert torch.equal(coef, choices()[method])
    checkfile = HERE / "results" / (name + "-verify.json")
    verify = json.loads(checkfile.read_bytes())
    assert verify["hashes"] == lock and len(verify["cases"]) == 5
    assert (
        min(x["ratio"] for x in verify["cases"]) >= 175
        and max(x["total"] for x in verify["cases"]) < 60
    )
    meta = {
        "selection_job": job,
        "selection_rule": sha(HERE / "select175.py"),
        "selection_hash": sha(HERE / "results" / (job + ".json")),
        "method": method,
        "version": name,
        "sha256": lock,
        "verification_job": verify["job"],
        "validators": {
            p: sha(HERE / p)
            for p in [
                "validation.py",
                "external.py",
                "../fresh174/trial.py",
                "../fresh174/report.py",
                "long.py",
            ]
        },
    }
    with (HERE / "locked.json").open("x") as f:
        f.write(json.dumps(meta, indent=2) + "\n")
    print(meta)


if __name__ == "__main__":
    if sys.argv[1] == "lock":
        lock_version(sys.argv[2])
    else:
        promote(sys.argv[1])
