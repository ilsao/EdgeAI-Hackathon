"""Copy a frozen, fully evaluated bundle and attach the local audit trail separately."""

import ast
import hashlib
import json
import shutil
import sys
from pathlib import Path

here = Path(__file__).resolve().parent
bundles = here.parents[1] / "highrate/submissions"


def digest(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def release(name):
    assert name in {"channelwise", "contextual", "cross"}
    source = bundles / name
    result = here / "results"
    pair = json.loads((result / f"paired-{name}.json").read_text())
    dev = json.loads((result / f"gate-{name}.json").read_text())
    val = json.loads((result / f"validation-{pair['job']}.json").read_text())
    stress = json.loads((result / f"stress-{name}.json").read_text())
    lock = json.loads((here.parent / name / "freeze.json").read_text())
    assert lock == dev["hash"] == pair["lock"] == stress["sha256"]
    assert pair["equal_packet_sizes"] and pair["candidate"] == val["overall"]
    assert (
        dev["eligible"]
        and dev["label"] == val["label"] == name
        and val["baseline_mismatches"] == 0
    )
    assert val["overall"]["over_time"] == 0 and val["overall"]["ratio"] > 173.43
    assert val["overall"]["performance"] >= 95
    assert all(stress[str(n)]["total_s"] < 60 for n in (4096, 8193, 16384))
    cohorts = json.loads((here / "cohorts.json").read_text())
    for split, report in (("dev", dev), ("validation", val)):
        assert digest(here / f"{split}.json") == cohorts[split]["sha256"]
        assert report["overall"]["n"] == cohorts[split]["n"]
    limits = {"compress.py": 2**20, "assets.pt": 100 * 2**20}
    assert set(lock) == set(limits) == {p.name for p in source.iterdir()}
    assert all(
        digest(source / k) == v and (source / k).stat().st_size <= limits[k]
        for k, v in lock.items()
    )
    ast.parse((source / "compress.py").read_text())
    dest = bundles / "final"
    path = result / "final.json"
    if dest.exists():
        previous = json.loads(path.read_text())
        assert previous["sha256"] == {p.name: digest(p) for p in dest.iterdir()}
        assert previous["version"] == name and previous["sha256"] == lock
    else:
        dest.mkdir()
        for k in limits:
            shutil.copyfile(source / k, dest / k)
    assert lock == {p.name: digest(p) for p in dest.iterdir()}
    out = {
        "version": name,
        "sha256": lock,
        "bytes": {k: (dest / k).stat().st_size for k in limits},
        "dev": dev["overall"],
        "validation": val["overall"],
        "dev_job": dev["job"],
        "validation_job": val["job"],
        "cohorts": cohorts,
        "stress_job": pair["stress_job"],
        "local_only": True,
        "performance_ge_96": val["overall"]["performance"] >= 96,
    }
    path.write_text(json.dumps(out, indent=2) + "\n")
    print(name, dest, lock)


if __name__ == "__main__":
    release(sys.argv[1])
