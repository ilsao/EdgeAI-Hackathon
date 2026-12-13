"""Only this process owns the experiment DAG, leases, promotions and the scoreboard."""

import fcntl
import os
import time
import traceback

from policy import SIZES, WEIGHT, assess, pick, promote, tasks
from poolio import POOL, REPO, freeze, make_dirs, read, sha, task_id, write

BATCH = (
    os.environ.get("SLURM_JOB_ID", "test") + "-" + os.environ.get("KV_SEQUENCE", "test")
)
STATE = POOL / "state.json"


def log(kind, **fields):
    row = {"time": time.time(), "kind": kind, "batch": BATCH, **fields}
    print(row, flush=True)
    with (POOL / "events" / "trace.jsonl").open("a") as f:
        import json

        f.write(json.dumps(row, allow_nan=False) + "\n")


def make_stage(group, plan, arms, stage, metrics):
    cfg = group["cfg"]
    if stage < 4:
        jobs = tasks(cfg, plan, arms, stage, time.time(), metrics)
    else:
        from formal import schedule

        jobs = schedule(cfg, arms, stage, "prepare" if stage == 4 else "evaluate")
    group.update(stage=stage, arms=arms, waiting={t["id"]: t for t in jobs})
    log("stage", name=cfg["name"], stage=stage, arms=arms, tasks=len(jobs))


def advance(group, plan):
    cfg = group["cfg"]
    name = cfg["name"]
    stage = group["stage"]
    if stage >= 4:
        from formal import finish_stage

        return finish_stage(group, log)
    metrics = {}
    for arm in group["arms"]:
        rows = group["rows"][arm]
        assert len(rows) == SIZES[stage] and {x["key"] for x in rows} == set(
            plan["order"][: SIZES[stage]]
        )
        metrics[arm] = assess(rows)
    keep = promote(stage, metrics, cfg.get("control", False))
    result = {
        "stage": stage,
        "n": SIZES[stage],
        "metrics": metrics,
        "keep": keep,
        "time": time.time(),
    }
    group["history"].append(result)
    write(POOL / "runs" / name / f"stage{stage}.json", result)
    log(
        "decision",
        name=name,
        stage=stage,
        delta={a: round(m["delta"], 4) for a, m in metrics.items()},
        keep=keep,
    )
    if not keep:
        group["status"] = "verified" if cfg.get("control") else "eliminated"
        return
    make_stage(group, plan, keep, stage + 1, metrics)


def accept(group, t, result):
    if t["stage"] < 4:
        rows = result["rows"]
        assert len(rows) == len(t["keys"])
        fresh = {arm: [] for arm in group["arms"]}
        for key, outputs in zip(t["keys"], rows, strict=True):
            for arm in group["arms"]:
                row = outputs[t["group"] + "." + arm]
                assert row["key"] == key and 0 < row["bytes"] <= row["raw"] / 175
                fresh[arm].append(row)
        for arm, items in fresh.items():
            group["rows"][arm].extend(items)
    else:
        group.setdefault("formal", {})[t["id"]] = result["rows"]
    del group["waiting"][t["id"]]


def summary(state):
    groups = {}
    for name, g in state["groups"].items():
        groups[name] = {
            k: g.get(k)
            for k in (
                "status",
                "stage",
                "arms",
                "history",
                "error",
                "cfg",
                "validation",
            )
        }
        groups[name]["remaining"] = len(g["waiting"])
        groups[name]["observations"] = {k: len(v) for k, v in g["rows"].items()}
    return {
        "batch": BATCH,
        "updated": time.time(),
        "groups": groups,
        "spent": state["spent"],
        "leases": len(state["active"]),
        "completed": state["completed"],
        "started": state["started"],
    }


def tick(state, plan, now):
    dirty = False
    for path in sorted((POOL / "inbox").glob("*.json")):
        if path.stem in state["groups"]:
            continue
        cfg = read(path)
        group = {
            "cfg": cfg,
            "status": "live",
            "history": [],
            "rows": {a: [] for a in cfg["arms"]},
            "waiting": {},
        }
        state["groups"][path.stem] = group
        try:
            assert cfg["name"] == path.stem and cfg["plan"] == plan["sha"]
            assert cfg["hash"] == freeze({k: v for k, v in cfg.items() if k != "hash"})
            for p, h in cfg["files"].items():
                assert sha(REPO / p) == h, p
            make_stage(group, plan, cfg["arms"], 0, {})
        except Exception as e:  # noqa: BLE001
            group.update(status="failed", error=str(e))
            log("invalid", name=path.stem, reason=str(e))
        dirty = True
    occupied = state["active"]
    for rank, claim in list(occupied.items()):
        t = claim["task"]
        g = state["groups"][t["group"]]
        lease = claim["lease"]
        p = POOL / "results" / (lease + ".json")
        h = POOL / "heart" / f"{rank}.json"
        heartbeat = read(h) if h.exists() else {}
        alive = heartbeat.get("lease") == lease and now - heartbeat.get("time", 0) < 40
        if (
            not p.exists()
            and claim["batch"] == BATCH
            and (
                now - claim["start"] < 100
                or alive
                and now - claim["start"] < (1500 if t["stage"] >= 4 else 360)
            )
        ):
            continue
        del occupied[rank]
        dirty = True
        result = read(p) if p.exists() else {"error": "expired lease"}
        error = result.get("error")
        if not error:
            try:
                assert (
                    result["id"] == t["id"]
                    and result["lease"] == lease
                    and str(result["worker"]) == rank
                )
                if g["status"] == "live":
                    accept(g, t, result)
                    state["completed"] += 1
                    write(
                        POOL / "accepted" / (t["id"] + ".json"),
                        {"lease": lease, "sha": sha(p)},
                    )
            except Exception:  # noqa: BLE001
                error = traceback.format_exc()[-1200:]
        state["spent"][t["category"]] += result.get("seconds", now - claim["start"])
        log(
            "finish",
            id=t["id"],
            name=t["group"],
            stage=t["stage"],
            rank=rank,
            lease=lease,
            error=error,
            seconds=result.get("seconds"),
        )
        if error and g["status"] == "live":
            if t["tries"] >= 2:
                g.update(status="failed", error=error)
            else:
                g["waiting"][t["id"]]["tries"] = t["tries"]
    for name, g in state["groups"].items():
        if g["status"] == "live" and not g["waiting"]:
            try:
                advance(g, plan)
            except Exception:  # noqa: BLE001
                g.update(status="failed", error=traceback.format_exc()[-1500:])
                log("aggregate_error", name=name, reason=g["error"])
            dirty = True
    reserved = {x["task"]["id"] for x in occupied.values()}
    queue = [
        v
        for g in state["groups"].values()
        if g["status"] == "live"
        for k, v in g["waiting"].items()
        if k not in reserved
    ]
    sec = state["spent"].copy()
    for c in occupied.values():
        sec[c["task"]["category"]] += c["task"]["cost"]
    drain = (POOL / "drain").exists()
    for r in range(16):
        if not queue or drain:
            break
        rank = str(r)
        if rank in occupied:
            continue
        hp = POOL / "heart" / f"{r}.json"
        if not hp.is_file():
            continue
        pulse = read(hp)
        if (
            now - pulse["time"] > 35
            or pulse["job"] != os.environ["SLURM_JOB_ID"]
            or pulse["phase"] == "running"
        ):
            continue
        t = pick(queue, sec, now, state["completed"] >= 32)
        queue.remove(t)
        sec[t["category"]] += t["cost"]
        t["tries"] += 1
        lease = task_id()
        occupied[rank] = {"batch": BATCH, "start": now, "lease": lease, "task": t}
        write(POOL / "tasks" / f"{r}.json", {**t, "batch": BATCH, "lease": lease})
        log(
            "assign", id=t["id"], name=t["group"], stage=t["stage"], rank=r, lease=lease
        )
        dirty = True
    if dirty:
        write(STATE, state)
        write(POOL / "summary.json", summary(state))
    return drain and not occupied


def main():
    make_dirs()
    with (POOL / "writer.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        plan = read(POOL / "plan.json")
        state = (
            read(STATE)
            if STATE.exists()
            else {
                "groups": {},
                "active": {},
                "spent": dict.fromkeys(WEIGHT, 0.0),
                "started": time.time(),
                "completed": 0,
            }
        )
        while not tick(state, plan, time.time()):
            write(POOL / "director.json", {"batch": BATCH, "heartbeat": time.time()})
            time.sleep(0.75)
        write(POOL / ("stop-" + BATCH), {"drained": True})


if __name__ == "__main__":
    main()
