"""Check all candidate-selection inputs and freeze a single candidate before validation."""

import json
from pathlib import Path

from build import ROOT, sha
from choose176 import final_choice

HERE = Path(__file__).resolve().parent


def read(k):
    return json.loads((HERE / k).read_bytes())


def main():
    name = "fit176"
    folder = ROOT / "highrate/submissions" / name
    locks = read(name + ".json")
    assert (
        set(locks) == {p.name for p in folder.iterdir()} == {"assets.pt", "compress.py"}
    )
    assert all(sha(folder / k) == v for k, v in locks.items())
    assert locks["assets.pt"] == read("../project175/project175.json")["assets.pt"]
    check = read("results/fit176-verify.json")
    assert check["hashes"] == locks and len(check["cases"]) == 7
    assert all(x["total"] < 60 and x["ratio"] >= 176.6 for x in check["cases"])
    parity = read("results/parity.json")
    assert (
        parity["lock"] == locks
        and len(parity["checks"]) == 4
        and all(x["equal"] for x in parity["checks"])
    )
    choice = read("selection.json")
    assert choice == final_choice(choice["job"])
    assert choice["online"] or choice["delayed"]["selected"] != "project175"
    files = [p.name for p in sorted(HERE.glob("*.py"))] + [
        "job.sbatch",
        "selection.json",
        "protocol.md",
        "selection.md",
        "results/fit176-verify.json",
        "results/parity.json",
        "../fresh174/trial.py",
        "../fresh174/report.py",
        "../fresh174/settings.py",
        "../fixed/validation.json",
        "../fixed/dev.json",
        "../project175/locked.json",
        "../response175/dev.py",
        "../response175/mc.py",
        "../rate174/experiment.py",
    ]
    files += [
        "results/" + str(job) + ".json"
        for job in [1022922, 1022975, 1023011, 1023032, choice["job"]]
    ]
    meta = {
        "version": name,
        "sha256": locks,
        "selection": choice,
        "verification": check["job"],
        "parity": parity["job"],
        "files": {k: sha(HERE / k) for k in files},
    }
    with (HERE / "locked.json").open("x") as out:
        out.write(json.dumps(meta, indent=2) + "\n")
    print(name, locks, choice)


if __name__ == "__main__":
    main()
