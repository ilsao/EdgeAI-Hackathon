"""Paired fixed validation audit and sensitivity to scoring or prompt split."""

import hashlib
import json
import os
import sys
from collections import Counter
from pathlib import Path

import numpy as np
from report import paired, summary

here = Path(__file__).resolve().parent
work = Path(os.environ["KV_WORK"])
job, name, panel = sys.argv[1:]
folder = here.parents[1] / "highrate/submissions" / name


def read(d):
    return json.loads(d.read_bytes())


def load(d):
    return [r for i in range(16) for r in read(work / d / f"{i}.json")]


expected = read(here / (name + ".json"))
assert all(
    hashlib.sha256((folder / k).read_bytes()).hexdigest() == v
    for k, v in expected.items()
)
rows = load("rate174/" + job)
prior = {r["id"]: r for r in load("fixed/1019603")}
fixed = here.parent / "fixed"
assert (
    hashlib.sha256((fixed / "validation.json").read_bytes()).hexdigest()
    == read(fixed / "cohorts.json")["validation"]["sha256"]
)
info = {r["id"]: r for r in read(fixed / "validation.json")}
assert prior.keys() == info.keys() and len(info) == 640
assert len(rows) == 1280 and all(r["lock"] == expected for r in rows)
ids = sorted(info)
modes = ["delayed", "prompt"]
groups = {mode: {r["id"]: r for r in rows if r["mode"] == mode} for mode in modes}
assert all(g.keys() == info.keys() for g in groups.values())
summaryfile = read(here / "results" / (job + ".json"))
check = {
    "hashes": expected,
    "job": job,
    "audit": os.environ["SLURM_ARRAY_JOB_ID"],
    "tasks": dict(Counter(r["task"] for r in info.values())),
}
for mode, g in groups.items():
    for rid, item in g.items():
        r = info[rid]
        assert (
            item["task"] == r["task"]
            and item["n"] == r["cut" if mode == "delayed" else "length"]
        )
        assert item["raw"] == 147456 * item["n"]
        assert item["versions"]["test"]["size"] * 174 <= item["raw"]
        assert item["peak"] <= 30 * 2**30
        if mode == "delayed":
            assert item["base"]["lb"] == prior[rid]["base"]
    for metric in ("lb", "contains", "exact"):

        def collect(g, metric):
            b = np.array([g[rid]["base"][metric] for rid in ids])
            p = np.array([g[rid]["versions"]["test"]["score"][metric] for rid in ids])
            return b, p

        b, p = collect(g, metric)
        orig = summaryfile[mode]["arms"]["test"][metric]
        assert abs(b.sum() - orig["base"]) < 1e-8 and abs(p.sum() - orig["pred"]) < 1e-8
        assert b.sum() > 0
        assert abs(100 * p.sum() / b.sum() - orig["performance"]) < 1e-8
        check[mode + "_" + metric] = {
            "lower": int((p < b).sum()),
            "higher": int((p > b).sum()),
            "same": int((p == b).sum()),
        }
    arm = summaryfile[mode]["arms"]["test"]
    assert (
        abs(
            sum(r["raw"] for r in g.values())
            / sum(r["versions"]["test"]["size"] for r in g.values())
            - arm["ratio"]
        )
        < 1e-8
    )
    assert arm["total"]["max"] < 60
    check[mode + "_timing"] = summary(
        [
            r["versions"]["test"]["restore"] + r["versions"]["test"]["load"]
            for r in g.values()
        ]
    )
    if mode == "delayed":
        b, p = collect(g, "lb")
        old = np.array([prior[rid]["pred"] for rid in ids])
        check["change_from_original"] = paired(p - old, b)
        check["old_restore"] = summary([prior[rid]["restore"] for rid in ids])
if panel != "none":
    sub = load("rate174/" + panel)
    assert len(sub) == 192
    check["panel_discrepancies"] = {}
    for key in ["raw", "size", "base", "score"]:
        count = 0
        for r in sub:
            x = groups[r["mode"]][r["id"]]
            if key in ("size", "score"):
                count += r["versions"]["test"][key] != x["versions"]["test"][key]
            else:
                count += r[key] != x[key]
        check["panel_discrepancies"][key] = count
check["mixtures"] = {}
# Resample paired articles; randomize the split independently of task IDs.
rng = np.random.default_rng(123741)
sample = np.argpartition(rng.random((20000, len(ids)), dtype=np.float32), 30, axis=1)[
    :, :30
]
# Shuffle the positions within each draw so no argpartition order is assumed.
sample = np.take_along_axis(
    sample, np.argsort(rng.random(sample.shape), axis=1), axis=1
)
for metric in ("lb", "contains", "exact"):
    (b0, p0), (b1, p1) = [collect(groups[m], metric) for m in modes]
    for num in (0, 5, 15, 25, 30):
        a = sample[:, :num]
        d = sample[:, num:]
        den = b1[a].sum(1) + b0[d].sum(1)
        nume = p1[a].sum(1) + p0[d].sum(1)
        good = den > 0
        perf = 100 * nume[good] / den[good]
        check["mixtures"][metric + str(num)] = {
            "expected_ratio": 100
            * (num * p1.sum() + (30 - num) * p0.sum())
            / (num * b1.sum() + (30 - num) * b0.sum()),
            "valid_draws": int(good.sum()),
            "below95": float((perf < 95).mean()),
            "interval": np.percentile(perf, [2.5, 97.5]).tolist(),
        }
print(check)
(here / "results" / (job + "-audit.json")).write_text(
    json.dumps(check, indent=2) + "\n"
)
