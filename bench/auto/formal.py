"""Official-like validation. Workers evict their dev model before creating fresh processes."""

import os
import subprocess
import sys
import tempfile
import time

from assemble import BENCH, REF, assemble, seal
from poolio import HERE, POOL, WORK, freeze, read, sha, write


def schedule(cfg, arms, stage, action):
    assert len(arms) == 1 and stage in (4, 5)
    name = "auto_" + cfg["name"] + "_" + arms[0]
    version = cfg["hash"][:16]
    tools = {p.name: sha(p) for p in (HERE / "formal.py", HERE / "assemble.py")}
    jobs = []
    for rank in range(16 if action == "evaluate" else 1):
        info = {
            "stage": stage,
            "action": action,
            "index": rank,
            "name": name,
            "group": cfg["name"],
            "arm": arms[0],
            "version": version,
            "hash": cfg["hash"],
            "tools": tools,
        }
        jobs.append(
            {
                **info,
                "id": freeze(info),
                "category": "confirm",
                "cost": {
                    "prepare": 110,
                    "evaluate": 560 if stage == 4 else 790,
                    "report": 8,
                }[action],
                "expected": 1.0,
                "sigma": 0.3,
                "novelty": 0.0,
                "created": time.time(),
                "tries": 0,
            }
        )
    return jobs


def execute(t):
    for file, d in t["tools"].items():
        assert sha(HERE / file) == d
    name, stage, action = t["name"], t["stage"], t["action"]
    mode = "delayed" if stage == 4 else "prompt"
    cfg = read(POOL / "bundles" / t["hash"] / "manifest.json")
    assert cfg["hash"] == t["hash"]
    here = BENCH / name
    job = "auto-" + t["version"]
    if action == "prepare":
        assemble(cfg, t["arm"], name)
    if stage == 5:
        assert read(here / "results/agnostic.json")["breakthrough"]
    log = POOL / "runs" / t["group"] / (t["lease"] + ".log")
    with (
        tempfile.TemporaryDirectory(dir=os.environ["TMPDIR"]) as tmp,
        log.open("w") as stream,
    ):
        env = dict(
            os.environ,
            SCRATCH_EVAL=tmp,
            TMPDIR=tmp,
            SLURM_ARRAY_JOB_ID=job,
            SLURM_ARRAY_TASK_ID=str(t["index"]),
            FAST_START=str(time.time()),
        )

        def run(file, *args):
            subprocess.run(
                [sys.executable, "-B", "-u", str(here / file), *args],
                stdout=stream,
                stderr=subprocess.STDOUT,
                env=env,
                check=True,
                timeout=1200,
            )

        if action == "prepare":
            if not (here / "locked.json").exists():
                for phase in ("encode", "decode"):
                    run("verify.py", phase, name)
                seal(name)
            path = here / "locked.json"
        elif action == "evaluate":
            for phase in ("prepare", "encode", "decode", "grade"):
                run("quick.py", phase, mode)
            path = WORK / "fastval" / job / mode / (str(t["index"]) + ".json")
        elif action == "report":
            run("quick_report.py", mode)
            path = here / "results" / ("agnostic.json" if stage == 4 else "aware.json")
        else:
            raise ValueError(action)
    return {
        "action": action,
        "file": str(path),
        "sha": sha(path),
        "index": t["index"],
        "name": name,
    }


def finish_stage(group, log):
    from pathlib import Path

    cfg = group["cfg"]
    items = list(group.pop("formal").values())
    for item in items:
        assert sha(Path(item["file"])) == item["sha"]
    row = items[0]
    name, action, stage = row["name"], row["action"], group["stage"]
    assert {v["index"] for v in items} == set(range(16 if action == "evaluate" else 1))
    if action == "prepare":
        next_action = "evaluate"
    elif action == "evaluate":
        next_action = "report"
    else:
        stats = read(Path(row["file"]))
        assert stats["n"] == (1108 if stage == 4 else 980)
        group.setdefault("validation", {})[str(stage)] = stats
        if stage == 4:
            best = read(REF / "results/agnostic.json")["groups"]
            previous = (
                read(POOL / "frontier.json")
                if (POOL / "frontier.json").exists()
                else {}
            )
            scores = {
                key: x["performance"]["estimate"] for key, x in stats["groups"].items()
            }
            high = {
                key: max(
                    stats["groups"][key]["best"],
                    best[key]["performance"]["estimate"],
                    previous.get(key, 0),
                )
                for key in scores
            }
            write(POOL / "frontier.json", {k: max(high[k], scores[k]) for k in scores})
            ok = stats["breakthrough"] and all(
                scores[k] > high[k] + 1e-9 for k in scores
            )
            log("validation", name=name, stage=stage, passed=ok, scores=scores)
            if not ok:
                group.update(status="validation_rejected")
                return
            group["stage"] = 5
            next_action = "evaluate"
        else:
            base = read(BENCH / "spectrum197/results/audit.json")
            first = group["validation"]["4"]
            assert first["locks"] == stats["locks"] and first["n"] + stats["n"] == 2088
            joint = (first["raw"] + stats["raw"]) / (first["size"] + stats["size"])
            ok = joint >= 175 and all(
                x["performance"]["estimate"] >= base[k]["performance"] - 1e-9
                and x["minimum"] >= 175
                and x["max_time"] < 60
                for k, x in stats["groups"].items()
            )
            group.update(status="champion_candidate" if ok else "aware_rejected")
            log("full", name=name, passed=ok, ratio=joint)
            write(
                POOL / "archive" / (name + ".json"),
                {
                    "accepted": ok,
                    "name": name,
                    "ratio": joint,
                    "validation": group["validation"],
                },
            )
            return
    jobs = schedule(cfg, group["arms"], group["stage"], next_action)
    group["waiting"] = {t["id"]: t for t in jobs}
    log("formal", name=name, stage=group["stage"], action=next_action, tasks=len(jobs))
