"""Pin the existing LongBench, RULER and QuALITY plans and the evaluated files."""

import hashlib
import json
import os
import re
from pathlib import Path

HERE = Path(__file__).resolve().parent
BENCH = HERE.parent
REFERENCE = BENCH / "residual202"
WORK = Path(os.environ["KV_WORK"])
STORE = WORK / "fresh174"
PLAN = "1021419"
DIGEST = "a3c50bc53d168fe2eca7d28ee947e38bb9746cec2fb9ac53b2c80b5ac37691af"
SUBMISSIONS = BENCH.parent / "highrate/submissions"


def read(path):
    return json.loads(path.read_bytes())


def save(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n")


def sha(data):
    return hashlib.sha256(data).hexdigest()


def submission(name):
    assert re.fullmatch(r"[A-Za-z0-9_-]+", name)
    folder = SUBMISSIONS / name
    hashes = {}
    for filename, limit in (("compress.py", 1 << 20), ("assets.pt", 100 << 20)):
        path = folder / filename
        if filename == "assets.pt" and not path.exists():
            continue
        assert path.stat().st_size <= limit
        with path.open("rb") as stream:
            hashes[filename] = hashlib.file_digest(stream, "sha256").hexdigest()
    return hashes


def locked(name):
    files = read(REFERENCE / "locked.json")["files"]
    for path in (
        "balance.py",
        "balance.json",
        "../fixed/validation.json",
        "../fresh174/trial.py",
        "../fresh174/settings.py",
        "../fresh174/report.py",
        "../distill/continuation.py",
        "../mixed/experiment.py",
        "../fusion200/results/1027631-shards.json",
    ):
        assert sha((REFERENCE / path).read_bytes()) == files[path], path
    folder = STORE / PLAN
    assert sha((folder / "plan.json").read_bytes()) == DIGEST
    assert sha((BENCH / "fresh174/results/plan.json").read_bytes()) == DIGEST
    rows = read(folder / "plan.json")["rows"]
    assert len(rows) == len({r["id"] for r in rows}) == 468
    locks = {
        "name": name,
        "submission": submission(name),
        "plan_sha256": DIGEST,
        "longbench_sha256": files["../fixed/validation.json"],
        "balance_sha256": files["balance.json"],
        "reference_sha256": files["../fusion200/results/1027631-shards.json"],
        "harness": {
            p: sha((HERE / p).read_bytes()) for p in ("validation.py", "evaluate.py")
        },
    }
    return folder, rows, locks


def directory(name, job, mode):
    assert mode in ("delayed", "prompt") and re.fullmatch(r"[A-Za-z0-9_-]+", job)
    return WORK / "tradeoff" / name / job / mode
