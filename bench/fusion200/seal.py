"""Lock one complete portable version after conformance tests."""

import json

from make import HERE, SUB, digest


def get(p):
    return json.loads((HERE / p).read_bytes())


def main():
    name = "fusion200"
    tests = get("results/fusion200-verify.json")
    parity = get("results/parity.json")
    lock = get(name + ".json")
    selection = get("release.json")
    assert get("selection.json")["pick"] == selection["delayed"] and not any(
        get("results/overlap.json").values()
    )
    assert selection["delayed"] == "fold" and selection["direct"] == "prior"
    assert any(r["active"] > 0 for r in parity["cases"])
    assert all(r["saved"] > 0 for r in parity["cases"])
    if selection["head"]:
        assert any(r["extra"] for r in parity["cases"])
    assert (
        lock
        == tests["hashes"]
        == parity["lock"]
        == {p.name: digest(p) for p in (SUB / name).iterdir()}
    )
    assert len(tests["cases"]) == 7 and all(
        x["total"] < 60 and x["ratio"] >= 185.1 for x in tests["cases"]
    )
    assert len(parity["cases"]) == 5 + int(selection["head"]) and all(
        x["equal"] for x in parity["cases"]
    )
    paths = [
        p.name
        for p in sorted(HERE.iterdir())
        if p.suffix in (".py", ".inc", ".sbatch", ".sh")
    ]
    paths += [
        "release.json",
        "../tangent199/compact.py",
        "../tangent199/locked.json",
        "training.json",
        "selection.json",
        "../spectrum197/spectrum197.json",
        "../refine198/refine198.json",
        "../refine198/locked.json",
        "../spectrum197/locked.json",
        "../factor193/thermal_dev.py",
        "../key196/key196.json",
        "../key196/locked.json",
        "../replay195/replay195.json",
        "../replay195/locked.json",
        "../replay195/views_dev.py",
        "../replay195/results/matched.json",
        "../detail194/locked.json",
        "../sentry192/bridge.py",
        "../sentry192/augment.py",
        "../focus188/full.py",
        *selection["traces"],
        "../detail194/detail194.json",
        "../detail194/results/contrast.json",
        "../factor193/rescue.py",
        "../factor193/results/rescue.json",
        "../sentry192/sentry192.json",
        "results/fusion200-verify.json",
        "results/parity.json",
        "fusion200.json",
        "protocol.md",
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
