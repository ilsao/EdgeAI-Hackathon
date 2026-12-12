"""Use the existing LongBench experiment with explicit hash and cohort checks."""

import json
import runpy
import sys
from pathlib import Path

from build import ROOT, sha

HERE = Path(__file__).resolve().parent
REF = HERE.parent / "rate174"


def check(name):
    expected = json.loads((HERE / (name + ".json")).read_bytes())
    assert set(expected) == {"assets.pt", "compress.py"}
    assert all(
        sha(ROOT / "highrate/submissions" / name / file) == digest
        for file, digest in expected.items()
    )
    return expected


if sys.argv[1] == "report":
    import os

    job = sys.argv[2]
    folder = Path(os.environ["KV_WORK"]) / "rate174" / job
    rows = [
        r for i in range(16) for r in json.loads((folder / f"{i}.json").read_bytes())
    ]
    names = [
        file.stem
        for file in HERE.glob("*175.json")
        if json.loads(file.read_bytes()) == rows[0]["lock"]
    ]
    assert len(names) == 1
    lock = check(names[0])
    assert all(r["lock"] == lock for r in rows)
    modes = {r["mode"] for r in rows}
    assert modes == {"delayed", "prompt"}
    count = len(rows) // 2
    assert count in (240, 640)
    src = "dev" if count == 240 else "validation"
    if count == 640:
        assert json.loads((HERE / "locked.json").read_bytes())["sha256"] == lock
    manifest = json.loads((HERE.parent / "fixed" / (src + ".json")).read_bytes())
    for mode in modes:
        view = [r for r in rows if r["mode"] == mode]
        assert len(view) == count and {r["id"] for r in view} == {
            r["id"] for r in manifest
        }
        assert all(r["raw"] >= 175 * r["versions"]["test"]["size"] for r in view)
    sys.argv = ["report.py", job]
    runpy.run_path(str(REF / "report.py"), run_name="__main__")
    (HERE / "results" / f"{job}.json").write_bytes(
        (REF / "results" / f"{job}.json").read_bytes()
    )
else:
    phase, src, name = sys.argv[1:]
    assert src in ("devfull", "valfull")
    lock = check(name)
    if src == "valfull":
        assert json.loads((HERE / "locked.json").read_bytes())["sha256"] == lock
    sys.argv = [
        "experiment.py",
        phase,
        src,
        name,
        "paired" if src == "valfull" else "fresh",
        "delayed,prompt",
    ]
    runpy.run_path(str(REF / "experiment.py"), run_name="__main__")
