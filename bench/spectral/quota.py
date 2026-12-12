"""Verify the overlap of documented completed allocations via Slurm accounting."""

import collections
import json
import re
import subprocess
import sys
from pathlib import Path

here = Path(__file__).resolve().parent
jobs = set()
for study in ("transfer", "distill", "latent", "spectral", *sys.argv[1:]):
    for line in (here.parent / study / "jobs.md").read_text().splitlines():
        if line.startswith("| 101"):
            jobs.update(re.findall(r"101[0-9]{4}", line.split("|")[1]))
raw = subprocess.run(
    [
        "sacct",
        "-n",
        "-X",
        "-j",
        ",".join(sorted(jobs)),
        "--parsable2",
        "-o",
        "JobID,Start,End,AllocTRES",
    ],
    capture_output=True,
    text=True,
    check=True,
).stdout
events = collections.defaultdict(collections.Counter)
closed = set()
for line in raw.splitlines():
    ident, start, end, tres = line.split("|")
    job = ident.split("_")[0]
    gpu = re.search(r"gres/gpu=(\d+)", tres)
    if not gpu or not start.startswith("20") or not end.startswith("20"):
        continue
    closed.add(job)
    events[start][job] += int(gpu.group(1))
    events[end][job] -= int(gpu.group(1))
running = collections.Counter()
times = sorted(events)
max_count = 0
over = []
for start, end in zip(times[:-1], times[1:]):  # noqa: RUF007 - the login host lacks itertools.pairwise
    running.update(events[start])
    n = sum(running.values())
    max_count = max(max_count, n)
    if n > 16:
        over.append(
            {
                "start": start,
                "end": end,
                "n": n,
                "jobs": {k: v for k, v in running.items() if v > 0},
            }
        )
summary = {
    "listed": len(jobs),
    "with_finished_allocations": len(closed),
    "peak": max_count,
    "over_limit": over,
}
print(json.dumps(summary, indent=2))
