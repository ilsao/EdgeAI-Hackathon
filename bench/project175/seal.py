"""Seal a single dev-selected submission and the unchanged validation protocol."""

import json
import sys
from pathlib import Path

from build import ROOT, sha

HERE = Path(__file__).resolve().parent


def read(k):
    return json.loads((HERE / k).read_bytes())


def main(job):
    name = "project175"
    folder = ROOT / "highrate/submissions" / name
    lock = read(name + ".json")
    assert (
        {p.name for p in folder.iterdir()} == set(lock) == {"compress.py", "assets.pt"}
    )
    assert all(sha(folder / f) == h for f, h in lock.items())
    assert lock["assets.pt"] == read("../response175/route175.json")["assets.pt"]
    selection = "results/" + job + ".json"
    report = read(selection)
    assert report["dev"] == 240 and report["race"] == 1200
    control = report["values"]["route175"]
    winner = report["best"]
    chosen = report["values"][winner]
    assert chosen["loss"] < control["loss"] and chosen["right"] >= control["right"]
    assert chosen["longbench"][0] <= 1.03 * control["longbench"][0]
    assert winner == read("recipe.json")["method"]
    test = "results/" + name + "-verify.json"
    verify = read(test)
    assert verify["hashes"] == lock and len(verify["cases"]) == 7
    assert min(x["ratio"] for x in verify["cases"]) >= 175
    assert max(x["total"] for x in verify["cases"]) < 60
    parity = read("results/parity.json")
    assert parity["lock"] == lock and parity["method"] == winner
    assert len(parity["checks"]) == 3 and all(x["equal"] for x in parity["checks"])
    files = [
        "export_project.py",
        "parity.py",
        "results/parity.json",
        "seal.py",
        "protocol.md",
        "project_dev.py",
        "shared_update.py",
        "recipe.json",
        "job.sbatch",
        "verify.py",
        "validation.py",
        "external.py",
        "audit.py",
        "long.py",
        "../fresh174/trial.py",
        "../fresh174/report.py",
        "../fresh174/settings.py",
        "../response175/locked.json",
        "../response175/dev.py",
        "../response175/mc.py",
        "../fixed/dev.json",
        "../fixed/validation.json",
        "../rate174/experiment.py",
        "../rate174/report.py",
        selection,
        test,
    ]
    meta = {
        "version": name,
        "selection_job": job,
        "method": winner,
        "sha256": lock,
        "verification_job": verify["job"],
        "files": {k: sha(HERE / k) for k in files},
    }
    with (HERE / "locked.json").open("x") as f:
        f.write(json.dumps(meta, indent=2) + "\n")
    print(meta)


if __name__ == "__main__":
    main(sys.argv[1])
