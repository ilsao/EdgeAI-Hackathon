"""Lock one complete portable version after conformance tests."""

import json

from make import HERE, SUB, digest


def get(p):
    return json.loads((HERE / p).read_bytes())


def main():
    name = "sentry192"
    tests = get("results/sentry192-verify.json")
    parity = get("results/parity.json")
    lock = get(name + ".json")
    selection = get("selection.json")
    assert selection["direct"] == "cascade"
    assert (
        lock
        == tests["hashes"]
        == parity["lock"]
        == {p.name: digest(p) for p in (SUB / name).iterdir()}
    )
    assert len(tests["cases"]) == 7 and all(
        x["total"] < 60 and x["ratio"] >= 185.1 for x in tests["cases"]
    )
    assert len(parity["cases"]) == 4 and all(x["equal"] for x in parity["cases"])
    paths = [
        p.name
        for p in sorted(HERE.iterdir())
        if p.suffix in (".py", ".inc", ".sbatch", ".sh")
    ]
    paths += [
        "results/development.json",
        "results/replicas.json",
        "results/augmented.json",
        "results/bridge.json",
        "results/nibble.json",
        "results/dev-paired.json",
        "results/cascade.json",
        "results/sentry192-verify.json",
        "results/parity.json",
        "sentry192.json",
        "protocol.md",
        "selection.json",
        "../focus188/focus188.json",
        "../exact185/exact185.json",
        "../pool185/pool185.json",
        "../fit176/fit176.json",
        "../fresh174/settings.py",
        "../fresh174/trial.py",
        "../fresh174/report.py",
        "../fixed/dev.json",
        "../fixed/validation.json",
        "../rate174/experiment.py",
        "../distill/continuation.py",
        "../response175/training.py",
    ]
    data = {
        "version": name,
        "sha256": lock,
        "files": {k: digest(HERE / k) for k in paths},
        "baseline": "fit176",
        "verification": tests["job"],
        "selection": selection,
    }
    with (HERE / "locked.json").open("x") as file:
        file.write(json.dumps(data, indent=2) + "\n")
    print(data["sha256"])


if __name__ == "__main__":
    main()
