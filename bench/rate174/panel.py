"""Rejoin diagnostic subset and cross-check every full-trial score and archive."""

import hashlib
import json
import os
import sys
from pathlib import Path

from report import paired, summary

here = Path(__file__).resolve().parent
work = Path(os.environ["KV_WORK"])
main, alternative, ruler, codec = sys.argv[1:]


def read(path):
    return json.loads(path.read_bytes())


def rows(job):
    return [x for j in range(16) for x in read(work / "rate174" / job / f"{j}.json")]


record = read(here / (codec + ".json"))
assert all(
    hashlib.sha256(
        (here.parents[1] / "highrate/submissions" / codec / name).read_bytes()
    ).hexdigest()
    == v
    for name, v in record.items()
)
target = read(here / "results" / (codec + "-verify.json"))
assert target["hashes"] == record and len(target["cases"]) == 5
assert all(
    r["bytes"] == r["cloned_bytes"] and r["ratio"] >= 174 for r in target["cases"]
)
raw = rows(main)
alternate = rows(alternative)
assert len(raw) == 1280 and len(alternate) == 288
small = {(x["id"], x["mode"]): x for x in rows("1020993")}
wanted = {r for r, _ in small}
assert len(wanted) == 96
assert all(x["id"] in wanted for x in alternate)
assert all(
    x["lock"] == record and x["raw"] >= x["versions"]["test"]["size"] * 174
    for x in raw + alternate
)
benchmarks = {}
for jobid in (main, alternative, ruler):
    assert read(here / "results" / f"{jobid}.json")["hashes"] == record
    benchmarks[jobid] = True
timing = []
totals = []
ratios = []
peaks = []


def add(load, restore, other, peak, raw, size):
    timing.append(restore + load)
    totals.append(other)
    ratios.append(raw / size)
    peaks.append(peak / 2**30)


for x in raw + alternate:
    ver = x["versions"]["test"]
    add(
        ver["load"],
        ver["restore"],
        x["pre"]
        + sum(ver[k] for k in ("compress", "dump", "load", "restore", "decode")),
        x["peak"],
        x["raw"],
        ver["size"],
    )
parts = [read(work / "ruler" / ruler / f"{i}.json") for i in range(16)]
assert all(p["lock"] == record for p in parts)
assert len({r["id"] for p in parts for r in p["rows"]}) == 128
for p in parts:
    for x in p["rows"]:
        add(0, x["restore"], x["seconds"], x["peak"], x["raw"], x["size"])
assert (
    len(totals) == 1696 and max(totals) < 60 and min(ratios) >= 174 and max(peaks) < 30
)
out = {
    "job": os.environ["SLURM_ARRAY_JOB_ID"],
    "hashes": record,
    "jobs": benchmarks,
    "n": len(totals),
    "total": summary(totals),
    "restore_with_load": summary(timing),
    "item_ratio": summary(ratios),
    "peak_GiB": max(peaks),
}
for mode in ("delayed", "prompt", "plain", "front", "custom"):
    group = [x for x in raw + alternate if x["mode"] == mode and x["id"] in wanted]
    assert len(group) == 96 and {x["id"] for x in group} == wanted
    data = {
        "ratio": sum(x["raw"] for x in group)
        / sum(x["versions"]["test"]["size"] for x in group)
    }
    for key in ("lb", "contains", "exact"):
        base = [x["base"][key] for x in group]
        scores = [x["versions"]["test"]["score"][key] for x in group]
        data[key] = paired(scores, base)
        if mode in ("delayed", "prompt"):
            assert all(small[(x["id"], mode)]["base"] == x["base"] for x in group)
            diff = [
                x["versions"]["test"]["score"][key]
                - small[(x["id"], mode)]["control"][key]
                for x in group
            ]
            data[key]["delta_vs_final"] = paired(diff, base)
    out[mode] = data
print(json.dumps(out, indent=2))
(here / "results" / (codec + "-combined.json")).write_text(
    json.dumps(out, indent=2) + "\n"
)
