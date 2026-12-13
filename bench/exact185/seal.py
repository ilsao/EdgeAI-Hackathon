"""Only the frozen exact recoding of fit176 is evaluated here."""

import json

from exactpack import DEST, HERE, digest


def get(p):
    return json.loads((HERE / p).read_bytes())


def main():
    verify = get("results/exact185-verify.json")
    tests = get("results/all.json")
    lock = get("exact185.json")
    assert lock == verify["hashes"] == {p.name: digest(p) for p in DEST.iterdir()}
    assert len(verify["cases"]) == 7 and all(
        x["exact_fit176"] and x["total"] < 60 for x in verify["cases"]
    )
    for tag in ("race", "delayed", "prompt"):
        x = tests[tag]
        assert x["count"] == 240 and x["identical"] and x["repacked"] >= 185
    paths = [
        p.name for p in sorted(HERE.iterdir()) if p.suffix in (".py", ".sh", ".sbatch")
    ]
    paths += [
        "exact185.json",
        "protocol.md",
        "results/exact185-verify.json",
        "results/all.json",
        "../fit176/fit176.json",
        "../lift185/lift185.json",
        "../fresh174/settings.py",
        "../fresh174/trial.py",
        "../fresh174/report.py",
        "../fixed/dev.json",
        "../fixed/validation.json",
        "../rate174/experiment.py",
        "../distill/continuation.py",
        "../response175/training.py",
    ]
    doc = {
        "version": "exact185",
        "sha256": lock,
        "files": {k: digest(HERE / k) for k in paths},
        "baseline": "fit176",
        "verification": verify["job"],
        "development": tests["job"],
        "calibration": "1025475",
    }
    with (HERE / "locked.json").open("x") as file:
        file.write(json.dumps(doc, indent=2) + "\n")
    print(lock)


if __name__ == "__main__":
    main()
