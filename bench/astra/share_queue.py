"""Let the next free Slurm worker take a queued diagnostic, longest first.

Control host only. Read earlier wall times, never generate or score answers.
Actual parts, names, seeds and inputs remain immutable. As in balance.py,
rename to an unclaimed path before replacing a descriptor. Only host.py
workers belonging to this private pool can consume the resulting tasks.
"""
import argparse
import json
import os
import time

from dispatch import POOL
from handoff_schedule import estimate
from balance import read

REPORTS = {"repfullrep", "legacyreport", "overview", "panels", "compatibility", "archive", "archive2"}
TRIALS = {"handoff", "repseed"}


def costs():
    # New 48-shard split, repfull used 16 shards on the same shuffled list.
    folder = POOL/"results"
    trial = read(folder/"repseed/run.json")
    prior = read(folder/"repfull/run.json")
    assert trial["op"] == "handoff" and trial["parts"] == 48
    assert trial["split"] == prior["split"] == "replication" and prior["parts"] == 16
    assert all("seed" not in item and "kinds" not in item for item in (trial, prior))
    values = [5.] * 48
    for i in range(16):
        for j, row in enumerate(read(folder/"repfull"/f"{i}.json")["rows"]):
            seconds = row["bf16"]["pre"] + 3*row["bf16"]["decode"]
            for name in trial["names"]:
                item = row["cost"][name]
                seconds += item["total"] - item["pre"] + 2*item["decode"]
            values[i+16*(j%3)] += seconds
    return {"repseed": values, "handoff": estimate()}


def release(path, item):
    stage = POOL/"assignments"
    stage.mkdir(exist_ok=True)
    stamp = time.time_ns()
    tmp = stage/f"{stamp}-{path.name}"
    dest = path.with_name(f'{item["priority"]:03d}-{stamp}-{item["tag"]}-{item["part"]:03d}.json')
    assert not dest.exists() and not tmp.exists()
    try:
        path.rename(tmp)
    except FileNotFoundError:
        return False  # The assigned worker has already taken this part.
    try:
        assert read(tmp) == item
        new = tmp.with_suffix(".new")
        new.write_text(json.dumps(dict(item, ranks=list(range(16))))+"\n")
        new.rename(dest)
    except BaseException:
        tmp.rename(path)
        raise
    return True


def queue(durations, apply):
    tasks = []
    for path in (POOL/"queued").glob("*.json"):
        if path.name.split("-")[2] not in REPORTS | durations.keys():
            continue
        try:
            item = read(path)
        except FileNotFoundError:
            continue
        tag = item["tag"]
        assert item["kind"] == "stats" and tag in REPORTS | TRIALS
        if len(item["ranks"]) != 1:
            continue
        seconds = durations[tag][item["part"]] if tag in TRIALS else 0.
        tasks.append((item["priority"], -seconds, path, item))
    if tasks:
        print("Eligible", len(tasks), "estimated GPU-seconds", round(-sum(t[1] for t in tasks)),
              "longest", round(-min(t[1] for t in tasks)), flush=True)
        for _, _, path, item in sorted(tasks):
            if apply and release(path, item):
                print("Released", path.name, flush=True)


if __name__ == "__main__":
    from replay import verify_host
    args = argparse.ArgumentParser(description=__doc__)
    args.add_argument("--apply", action="store_true")
    args.add_argument("--reports-only", action="store_true")
    options = args.parse_args()
    verify_host()
    assert POOL.stat().st_uid == os.getuid() and not POOL.stat().st_mode & 0o077
    queue({} if options.reports_only else costs(), options.apply)
