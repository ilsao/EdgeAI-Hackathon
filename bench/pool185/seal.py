"""Lock the selected artifact and evaluation code before any validation prompts are run."""

import json

from packaging185 import HERE, ROOT, sha


def get(path):
    return json.loads((HERE / path).read_bytes())


def seal():
    path = ROOT / "pool185"
    lock = get("pool185.json")
    assert set(lock) == {p.name for p in path.iterdir()} == {"assets.pt", "compress.py"}
    assert all(sha(path / k) == v for k, v in lock.items())
    checks = get("results/pool185-verify.json")
    assert len(checks["cases"]) == 7 and checks["hashes"] == lock
    assert all(r["total"] < 60 and r["ratio"] >= 185.1 for r in checks["cases"])
    parity = get("results/parity.json")
    assert len(parity["checks"]) == 4 and parity["lock"] == lock
    assert all(r["tensors_equal"] and r["size_or_packet"] for r in parity["checks"])
    files = [
        q.name for q in sorted(HERE.iterdir()) if q.suffix in (".py", ".sh", ".sbatch")
    ]
    files += [
        "protocol.md",
        "selection.md",
        "selection.json",
        "pool185.json",
        "../lift185/lift185.json",
        "../fit176/fit176.json",
        "../fresh174/settings.py",
        "../fresh174/trial.py",
        "../fresh174/report.py",
        "../fixed/dev.json",
        "../fixed/validation.json",
        "../rate174/experiment.py",
        "../distill/continuation.py",
    ]
    files += [
        "results/" + k + ".json"
        for k in (
            "split",
            "ranking",
            "short",
            "prefix",
            "dev-shards",
            "short-risk",
            "actual-risk",
            "pool185-verify",
            "parity",
        )
    ]
    data = {
        "version": "pool185",
        "sha256": lock,
        "selection": get("selection.json"),
        "files": {k: sha(HERE / k) for k in files},
        "verification": checks["job"],
        "parity": parity["job"],
    }
    with (HERE / "locked.json").open("x") as f:
        f.write(json.dumps(data, indent=2) + "\n")
    print(data["version"], data["sha256"])


if __name__ == "__main__":
    seal()
