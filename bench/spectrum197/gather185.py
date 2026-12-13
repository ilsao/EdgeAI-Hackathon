"""Assemble independent shards without overwriting worker outputs, then score both suites."""

import hashlib
import json
import os
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = Path(os.environ["KV_WORK"])
JOB = os.environ["SLURM_ARRAY_JOB_ID"]


def execute(*args):
    subprocess.run(
        [sys.executable, "-u", str(HERE / (args[0] + ".py")), *args[1:]], check=True
    )


def gather(mapping):
    ledger = {}
    for suite, source in mapping.items():
        assert len(source) == 16 and suite in ("fresh174", "rate174")
        dest = ROOT / suite / JOB
        dest.mkdir(exist_ok=False, parents=True)
        ledger[suite] = []
        for sh, id_ in enumerate(source):
            orig = ROOT / suite / id_ / f"{sh}.json"
            raw = orig.read_bytes()
            assert json.loads(raw)
            (dest / orig.name).write_bytes(raw)
            assert raw == (dest / orig.name).read_bytes()
            ledger[suite].append(
                {"job": id_, "index": sh, "sha256": hashlib.sha256(raw).hexdigest()}
            )
    (HERE / "results" / (JOB + "-shards.json")).write_text(
        json.dumps(ledger, indent=2) + "\n"
    )
    execute("long", "report", JOB)
    execute("external", "report", JOB)
    execute("audit", JOB, JOB)
    execute("compare185")
    execute("risk185")
    execute("history")


if __name__ == "__main__":
    ids = sys.argv[1:]
    if len(ids) == 2:
        ids = [ids[0]] * 8 + [ids[1]] * 8
    if len(ids) == 16:
        ids *= 2
    assert len(ids) == 32 and all(s.isdigit() for s in ids)
    gather({"fresh174": ids[:16], "rate174": ids[16:]})
