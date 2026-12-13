"""Run against temporary state. Do not touch real experiment results."""

import os
import tempfile
from pathlib import Path

import coord
import formal
from assemble import code_for
from policy import WEIGHT, pick
from poolio import POOL, freeze, read, sha, write
from rankings import pareto


def test_leases(tmp):
    plan = read(POOL / "plan.json")
    coord.POOL = tmp
    coord.STATE = tmp / "state.json"
    for key in ("events", "inbox", "tasks", "results", "heart", "accepted"):
        (tmp / key).mkdir(exist_ok=True)
    cfg = {
        "plan": plan["sha"],
        "name": "canary",
        "arms": ["one"],
        "files": {},
        "expected": 0.0,
        "sigma": 0.1,
        "novelty": 0.0,
        "category": "risk",
        "code": "unit",
    }
    cfg["hash"] = freeze(cfg)
    write(tmp / "inbox/canary.json", cfg)
    state = {
        "groups": {},
        "active": {},
        "spent": dict.fromkeys(WEIGHT, 0.0),
        "completed": 0,
        "started": 0,
    }
    write(
        tmp / "heart/0.json",
        {"job": os.environ["SLURM_JOB_ID"], "time": 1.0, "phase": "ready"},
    )
    coord.tick(state, plan, 2)
    old = state["active"]["0"]
    write(
        tmp / "heart/1.json",
        {"job": os.environ["SLURM_JOB_ID"], "time": 123.0, "phase": "ready"},
    )
    coord.tick(state, plan, 124)
    new = state["active"]["1"]
    assert old["task"]["id"] == new["task"]["id"] and old["lease"] != new["lease"]

    def results(t):
        return [
            {
                "canary.one": {
                    "key": k,
                    "score": [1, 1, 1, 0, 0],
                    "bytes": 100,
                    "raw": 20000,
                    "extra": 1,
                    "shared": 2,
                    "peak": 20,
                }
            }
            for k in t["task"]["keys"]
        ]

    for i, t in enumerate((old, new)):
        write(
            tmp / "results" / (t["lease"] + ".json"),
            {
                "rows": results(t),
                "id": t["task"]["id"],
                "worker": i,
                "lease": t["lease"],
                "seconds": 1.0,
            },
        )
    write(tmp / "drain", {})
    assert coord.tick(state, plan, 125)
    assert read(coord.STATE)["completed"] == 1
    assert len(state["groups"]["canary"]["rows"]["one"]) == 1
    assert coord.tick(read(coord.STATE), plan, 126)
    print("PASS expired lease, late duplicate, drain and checkpoint recovery")


def test_validation(tmp):
    formal.POOL = tmp
    cfg = read(POOL / "inbox/a205.json")
    test = tmp / "agnostic.json"

    def trial(ok):
        data = {
            "n": 1108,
            "breakthrough": ok,
            "groups": {
                k: {"performance": {"estimate": 101.0 if ok else 90.0}, "best": 99.0}
                for k in ("longbench_delayed", "ruler", "quality_delayed")
            },
        }
        write(test, data)
        g = {
            "cfg": cfg,
            "stage": 4,
            "arms": ["coverage"],
            "formal": {
                "test": {
                    "action": "report",
                    "name": "mock",
                    "index": 0,
                    "file": str(test),
                    "sha": sha(test),
                }
            },
        }
        formal.finish_stage(g, lambda *a, **kw: None)
        return g

    assert trial(False)["status"] == "validation_rejected"
    promoted = trial(True)
    assert promoted["stage"] == 5 and len(promoted["waiting"]) == 16
    assert trial(True)["status"] == "validation_rejected"
    print("PASS conditional 1108 to 980, reject ties")


def main():
    with tempfile.TemporaryDirectory() as d:
        test_leases(Path(d))
        test_validation(Path(d))
    assert pareto({"a": [1, 2], "b": [2, 1], "c": [0, 1]}) == ["a", "b"]
    tasks = [
        {"created": 0, "category": "risk", "cost": 4},
        {"created": 200, "category": "confirm", "cost": 20},
    ]
    assert pick(tasks, dict.fromkeys(WEIGHT, 0), 201, True) == tasks[0]
    for name in ("a205", "b205", "c205", "b206"):
        cfg = read(POOL / "inbox" / (name + ".json"))
        for arm in cfg["arms"]:
            code_for(cfg, arm)
    print("PASS Pareto, starvation protection and 12 independent source builds")


if __name__ == "__main__":
    main()
