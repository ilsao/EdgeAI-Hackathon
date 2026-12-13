"""Lock one complete portable version after conformance tests."""

import json

from make import HERE, SUB, digest


def get(p):
    return json.loads((HERE / p).read_bytes())


def main():
    name = "residual202"
    tests = get("results/residual202-verify.json")
    parity = get("results/parity.json")
    lock = get(name + ".json")
    selection = get("release.json")
    assert selection["delayed"] == get("selection.json")["pick"] and selection[
        "direct"
    ] in ("batch", "cap48", "reference")
    assert not any(get("../fusion200/results/overlap.json").values())
    assert any(r["active"] > 0 for r in parity["cases"])
    assert all(r["saved"] > 0 for r in parity["cases"] if r["direct"])
    assert sum(r["direct"] for r in parity["cases"]) == 4
    assert (
        lock
        == tests["hashes"]
        == parity["lock"]
        == {p.name: digest(p) for p in (SUB / name).iterdir()}
    )
    assert len(tests["cases"]) == 7 and all(
        x["total"] < 60 and x["ratio"] >= 175 for x in tests["cases"]
    )
    assert len(parity["cases"]) == 6 and all(x["equal"] for x in parity["cases"])
    paths = [
        p.name
        for p in sorted(HERE.iterdir())
        if p.suffix in (".py", ".inc", ".sbatch", ".sh")
    ]
    paths += [
        "release.json",
        "balance.json",
        "../mixed/experiment.py",
        "../fusion200/results/1027631-shards.json",
        "../fusion200/results/history.json",
        "../tangent199/compact.py",
        "../tangent199/locked.json",
        "../fusion200/training.json",
        "../fusion200/locked.json",
        "../fusion200/formats.py",
        "../timing/speed.py",
        "../timing/protocol.md",
        "../timing/results/stress.json",
        "../timing/results/aware.json",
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
        "results/residual202-verify.json",
        "results/parity.json",
        "residual202.json",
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
