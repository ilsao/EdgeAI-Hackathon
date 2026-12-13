"""Aggregate development shards, create exactly one export, and verify before validation."""

import subprocess
import sys
import time

from shared185 import HERE, f, folder


def step(name, *args):
    subprocess.run(
        [sys.executable, "-u", str(HERE / (name + ".py")), *args], check=True
    )


def main():
    if f.shard != 0 or sys.argv[1] == "exit":
        return
    job = sys.argv[2]
    if sys.argv[1] == "finish":
        count = 0
        until = time.monotonic() + 210
        while time.monotonic() < until:
            count = len(list(folder(job).glob("full-*.json")))
            if count == 16:
                break
            time.sleep(3)
        assert count == 16, count
        step("full185", "report", job)
        step("choose185", job)
        step("build185", "final")
    if sys.argv[1] in ("finish", "verify"):
        subprocess.run(
            ["bash", str(HERE / "job.sbatch"), "verify", "lift185"], check=True
        )
        step("parity185")
    step("seal185")


if __name__ == "__main__":
    main()
