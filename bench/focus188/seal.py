"""Lock one complete portable version after conformance tests."""

import json

from make import HERE, SUB, digest


def get(p):
    return json.loads((HERE / p).read_bytes())


def main():
    name = "focus188"
    tests = get("results/focus188-verify.json")
    parity = get("results/parity.json")
    lock = get(name + ".json")
    selection = get("selection.json")
    assert not selection["more"]
    repeat = get("results/repeat-1025699.json")
    assert (
        repeat["code"] == lock["compress.py"] == get("results/changes.json")["source"]
    )
    assert len(repeat["tests"]) == 2 and all(
        t["different_v"] == [0, 0, 0] for t in repeat["tests"]
    )
    assert get("results/stable-risk.json")["n"] == 240
    assert get("results/replay.json")["race"]["wide"]["n"] == 1200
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
        "results/changes.json",
        "results/replay.json",
        "results/stable-risk.json",
        "results/repeat-1025699.json",
        "results/extended.json",
        "results/extended-risk.json",
        "focus188.json",
        "protocol.md",
        "selection.json",
        "results/focus188-verify.json",
        "results/parity.json",
        "results/widths.json",
        "results/align.json",
        "results/answers-risk.json",
        "results/checked-shards.json",
        "results/refine.json",
        "results/refine-risk.json",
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
