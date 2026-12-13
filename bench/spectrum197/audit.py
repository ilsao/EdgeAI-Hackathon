"""Independent post-lock coverage, score, budget, and drift audit. No plaintext answers."""

import hashlib
import json
import os
import sys
from pathlib import Path

import numpy as np

here = Path(__file__).resolve().parent
root = here.parents[1]


def read(path):
    return json.loads(path.read_bytes())


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def load(name, job):
    base = Path(os.environ["KV_WORK"]) / name / job
    return [r for i in range(16) for r in read(base / f"{i}.json")]


def check_ratio(items):
    ratios = [r / s for r, s in items]
    assert min(ratios) >= 0.5
    return {
        "ratio": sum(r for r, s in items) / sum(s for r, s in items),
        "minimum": min(ratios),
        "below185": sum(q < 185 for q in ratios),
    }


def audit(vjob, lobby):
    lock = read(here / "locked.json")
    version = lock["version"]
    folder = root / "highrate/submissions" / version
    assert (
        set(lock["sha256"])
        == {f.name for f in folder.iterdir()}
        == {"compress.py", "assets.pt"}
    )
    assert all(digest(folder / k) == val for k, val in lock["sha256"].items())
    assert all(digest(here / k) == val for k, val in lock["files"].items())
    tracking = {
        "version": version,
        "validation": vjob,
        "longbench": lobby,
        "checksums": lock["sha256"],
    }
    old = here.parent / "fresh174/results"
    plan = read(old / "plan.json")
    data = read(here / "results" / f"{vjob}-audit.json")
    report = read(here / "results" / f"{vjob}.json")
    prior = read(old / "1021433-audit.json")
    assert data["plan"] == digest(old / "plan.json") == prior["plan_sha256"]
    assert data["locks"] == {version: lock["sha256"]}
    keys = {r["id"] for r in plan["rows"] if r["task"] == "quality"}
    others = {r["id"] for r in plan["rows"] if r["task"] != "quality"}
    assert len(keys) == 340 and len(others) == 128
    history = {(r["id"], r["group"]): r for r in prior["scores"]}
    for m in ["quality_delayed", "quality_prompt", "ruler"]:
        rows = data["groups"][m]
        assert {r["id"] for r in rows} == (others if m == "ruler" else keys)
        assert len({r["id"] for r in rows}) == len(rows)
        pkt = data["packets"][m]
        indexed = {
            k: (p["bf16"]["answers"][k]["score"], p[version]["answers"][k]["score"])
            for p in pkt
            for k in p["bf16"]["answers"]
        }
        assert {r["id"]: (r["bf16"], r[version]) for r in rows} == indexed
        for p in pkt:
            assert len(p[version]["answers"]) == (4 if m == "quality_delayed" else 1)
        base = sum(v[0] for v in indexed.values())
        total = sum(v[1] for v in indexed.values())
        changed = sum(v[0] != history[k, m]["bf16"] for k, v in indexed.items())
        values = check_ratio([(p["raw"], p[version]["size"]) for p in pkt])
        values.update(
            n=len(rows),
            baseline_differences=changed,
            base=base,
            score=total,
            performance=100 * total / base,
        )
        assert abs(values["performance"] - report[m]["performance"]["estimate"]) < 1e-7
        assert abs(values["ratio"] - report[m]["cost"]["ratio"]) < 1e-7
        tracking[m] = values
    lb = load("rate174", lobby)
    prev = load("rate174", "1021049")
    manifests = here.parent / "fixed"
    assert (
        digest(manifests / "validation.json")
        == read(manifests / "cohorts.json")["validation"]["sha256"]
    )
    prompts = {r["id"]: r for r in read(manifests / "validation.json")}
    assert len(prompts) == 640
    expected = {(key, m) for key in prompts for m in ("delayed", "prompt")}
    assert all(x["lock"] == lock["sha256"] for x in lb)
    reference = {(r["id"], r["mode"]): r for r in prev}
    assert set(reference) == expected
    lb_report = read(here / "results" / f"long-{lobby}.json")
    for x in lb:
        key = x["id"], x["mode"]
        expected.remove(key)
        assert x["base"] == reference[key]["base"]
        manifest = prompts[x["id"]]
        assert x["task"] == manifest["task"]
        assert x["n"] == manifest["cut" if x["mode"] == "delayed" else "length"]
        assert x["raw"] == 147456 * x["n"]
    assert not expected
    for mode in ("delayed", "prompt"):
        group = [x for x in lb if x["mode"] == mode]
        scores = np.array(
            [[x["base"]["lb"], x["versions"]["test"]["score"]["lb"]] for x in group]
        )
        values = check_ratio([(x["raw"], x["versions"]["test"]["size"]) for x in group])
        b, c = scores.sum(0)
        values.update(n=len(group), base=b, score=c, performance=100 * c / b)
        assert (
            abs(
                values["performance"]
                - lb_report[mode]["arms"]["test"]["lb"]["performance"]
            )
            < 1e-7
        )
        assert abs(values["ratio"] - lb_report[mode]["arms"]["test"]["ratio"]) < 1e-7
        tracking["longbench_" + mode] = values
    print(json.dumps(tracking, indent=2))
    (here / "results" / "audit.json").write_text(json.dumps(tracking, indent=2) + "\n")


if __name__ == "__main__":
    audit(*sys.argv[1:])
