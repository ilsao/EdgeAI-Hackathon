"""One locked submission and BF16 on the unchanged external validation plan."""

import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "fresh174"))
from settings import ROOT, SHARD, STORE, read, sha
from trial import grade, run

PLAN = "1021419"
DIGEST = "a3c50bc53d168fe2eca7d28ee947e38bb9746cec2fb9ac53b2c80b5ac37691af"


def locked():
    freeze = read(HERE / "locked.json")
    for filename, digest in freeze["files"].items():
        assert sha((HERE / filename).read_bytes()) == digest
    version = freeze["version"]
    lock = read(HERE / (version + ".json"))
    assert lock == freeze["sha256"]
    for filename, h in lock.items():
        assert (
            sha((ROOT / "highrate/submissions" / version / filename).read_bytes()) == h
        )
    folder = STORE / PLAN
    assert (
        sha((folder / "plan.json").read_bytes())
        == DIGEST
        == sha((HERE.parent / "fresh174/results/plan.json").read_bytes())
    )
    rows = read(folder / "plan.json")["rows"]
    assert len(rows) == 468
    return folder, rows, version, {version: lock}


def main():
    phase = sys.argv[1]
    folder, rows, _version, locks = locked()
    rows = [r for r in rows if r["shard"] == SHARD]
    if phase == "grade":
        grade(rows, DIGEST, locks)
    else:
        assert phase in ("encode", "decode")
        run(folder, rows, locks, phase)


if __name__ == "__main__":
    main()
