"""Assign intact packets by historic runtime. No predictions or answer fields used for assignment."""

import json

from validation import DIGEST, HERE, PLAN, STORE, read, sha

ROOT = STORE.parent
PRIOR = "1027631"
SUITES = ("rate174", "fresh174")


def shards(parent):
    hashes = read(HERE.parent / "fusion200/results/1027631-shards.json")
    for sh in range(16):
        p = ROOT / parent / PRIOR / f"{sh}.json"
        assert sha(p.read_bytes()) == hashes[parent][sh]["sha256"]
        data = read(p)
        if parent == "fresh174":
            assert data["plan_sha256"] == DIGEST
            data = data["items"]
        yield from data


def balance(mode):
    jobs = []
    original = [0.0] * 16
    for suite in ("lb", "ext"):
        if suite == "lb":
            where = {
                r["id"]: r["shard"] for r in read(HERE.parent / "fixed/validation.json")
            }
            for r in shards("rate174"):
                if r["mode"] != mode:
                    continue
                v = r["versions"]["test"]
                estimate = r["pre"] + sum(
                    v[k] for k in ("compress", "dump", "load", "restore", "decode")
                )
                jobs.append((estimate, suite, r["id"]))
                original[where[r["id"]]] += estimate
        else:
            file = STORE / PLAN / "plan.json"
            assert sha(file.read_bytes()) == DIGEST
            where = {
                r["doc" if mode == "delayed" else "id"]: r["shard"]
                for r in read(file)["rows"]
            }
            for r in shards("fresh174"):
                if r["mode"] != mode:
                    continue
                v = r["fusion200"]
                estimate = (
                    r["pre"]
                    + v["compress"]
                    + v["restore"]
                    + sum(a["decode"] for a in v["answers"].values())
                )
                jobs.append((estimate, suite, r["key"]))
                original[where[r["key"]]] += estimate
    bins = [0.0] * 16
    plans = {"lb": {}, "ext": {}}
    for estimate, suite, key in sorted(jobs, reverse=True):
        task = min(range(16), key=bins.__getitem__)
        bins[task] += estimate
        assert key not in plans[suite]
        plans[suite][key] = task
    assert len(plans["lb"]) == 640 and len(plans["ext"]) == (
        213 if mode == "delayed" else 340
    )
    print(mode, "estimated seconds", min(original), max(original), min(bins), max(bins))
    return {"assignment": plans, "original": original, "balanced": bins}


if __name__ == "__main__":
    out = {k: balance(k) for k in ("delayed", "prompt")}
    (HERE / "balance.json").write_text(json.dumps(out, sort_keys=True) + "\n")
