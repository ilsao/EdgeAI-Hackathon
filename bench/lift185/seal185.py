"""Authenticate the only candidate and scoring plan before using validation."""

import json
from pathlib import Path

from build import ROOT, sha
from choose185 import choose

HERE = Path(__file__).resolve().parent


def read(p):
    return json.loads((HERE / p).read_bytes())


def seal():
    name = "lift185"
    folder = ROOT / "highrate/submissions" / name
    locks = read(name + ".json")
    assert (
        set(locks) == {p.name for p in folder.iterdir()} == {"assets.pt", "compress.py"}
    )
    assert all(sha(folder / k) == v for k, v in locks.items())
    check = read("results/lift185-verify.json")
    assert check["hashes"] == locks and len(check["cases"]) == 7
    assert all(x["total"] < 60 and x["ratio"] >= 185.1 for x in check["cases"])
    parity = read("results/parity.json")
    assert (
        parity["lock"] == locks
        and len(parity["checks"]) == 4
        and all(x["wire"] and x["equal"] for x in parity["checks"])
    )
    selection = read("selection.json")
    assert choose(selection["job"]) == selection
    files = [p.name for p in sorted(HERE.glob("*.py"))]
    files += [
        "dev.sbatch",
        "eval.sbatch",
        "job.sbatch",
        "encoder.inc",
        "pilot.inc",
        "selection.json",
        "selection.md",
        "protocol.md",
        "../fit176/locked.json",
        "../fit176/fit176.json",
        "../fresh174/trial.py",
        "../fresh174/settings.py",
        "../fresh174/report.py",
        "../fixed/dev.json",
        "../fixed/validation.json",
        "../response175/dev.py",
        "../response175/mc.py",
        "../response175/probes.py",
        "../fit176/pair176.py",
        "../fit176/broad176.py",
        "../fit176/panel176.py",
        "../rate174/experiment.py",
        "../distill/continuation.py",
    ]
    files += [
        "results/" + k + ".json"
        for k in (
            "1024266-wire",
            "1024266-plus",
            "1024470-allocation",
            "1024571-refine",
            "1024571-teacher",
            "1024571-surrogate",
            "1024571-paired",
            selection["job"] + "-full",
            "lift185-verify",
            "parity",
        )
    ]
    meta = {
        "version": name,
        "sha256": locks,
        "selection": selection,
        "verification": check["job"],
        "parity": parity["job"],
        "files": {k: sha(HERE / k) for k in files},
    }
    with (HERE / "locked.json").open("x") as out:
        out.write(json.dumps(meta, indent=2) + "\n")
    print("Sealed", name, locks, selection)


if __name__ == "__main__":
    seal()
