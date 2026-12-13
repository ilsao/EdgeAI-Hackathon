"""Historical leaders and comparable, non-dominated results at two different scopes."""

from poolio import HERE, POOL, read, sha, write

BASE = HERE.parent
DELAY = ("longbench_delayed", "ruler", "quality_delayed")
ALL = DELAY + ("longbench_prompt", "quality_prompt")


def pareto(points):
    def dominates(x, y):
        assert len(x) == len(y)
        return all(a >= b for a, b in zip(x, y, strict=True)) and any(
            a > b for a, b in zip(x, y, strict=True)
        )

    return [
        name
        for name, v in points.items()
        if not any(dominates(z, v) for z in points.values())
    ]


def baseline():
    scores = {}
    full = {}
    fast = {}
    for name in (
        "project175",
        "fit176",
        "lift185",
        "pool185",
        "exact185",
        "focus188",
        "sentry192",
        "detail194",
        "replay195",
        "key196",
        "spectrum197",
        "refine198",
        "tangent199",
        "fusion200",
    ):
        directory = BASE / name / "results"
        audit = read(directory / "audit.json")
        info = {k: audit[k]["performance"] for k in ALL}
        rate = directory / "risk.json"
        if rate.exists() and "ratio" in read(rate):
            ratio = read(rate)["ratio"]
            if ratio >= 175:
                full[name] = [ratio, *[info[k] for k in ALL]]
        if name == "fit176":
            full[name] = [2407354122240 / 13382643072, *[info[k] for k in ALL]]
        # Never compare the 2,088-question compression ratio to a delayed-only one.
        fast[name] = [info[k] for k in DELAY]
        scores[name] = {
            "scores": info,
            "source": str(audit["validation"]),
            "sha256": sha(directory / "audit.json"),
        }
    for path in [
        BASE / "residual202/results/agnostic.json",
        *BASE.glob("auto_*/results/agnostic.json"),
    ]:
        r = read(path)
        assert r["n"] == 1108
        info = {k: r["groups"][k]["performance"]["estimate"] for k in DELAY}
        scores[r["name"]] = {
            "scores": info,
            "source": r["job"],
            "sha256": sha(path),
            "delayed_ratio": r["ratio"],
        }
        fast[r["name"]] = list(info.values())
    for path in (POOL / "archive").glob("auto_*.json"):
        r = read(path)
        groups = {**r["validation"]["4"]["groups"], **r["validation"]["5"]["groups"]}
        full[r["name"]] = [
            r["ratio"],
            *[groups[k]["performance"]["estimate"] for k in ALL],
        ]
    roles = {
        "champion": "spectrum197",
        "longbench": "residual202",
        "ruler": "refine198",
        "quality": "exact185",
        "speed_reference": "fit176",
    }
    return {
        "roles": roles,
        "history": scores,
        "delayed_score_front": pareto(fast),
        "full_rate_and_score_front": pareto(full),
        "full_axes": ["ratio", *ALL],
        "full_values": full,
    }


def report():
    import json
    import statistics
    from datetime import datetime

    state = read(POOL / "summary.json")
    rows = [
        json.loads(line)
        for line in (POOL / "events/trace.jsonl").read_text().splitlines()
        if line.endswith("}")
    ]
    ends = [r for r in rows if r["kind"] == "finish" and r["error"] is None]
    stages = {}
    for stage in range(6):
        data = [x["seconds"] for x in ends if x["stage"] == stage]
        if data:
            stages[str(stage)] = {
                "tasks": len(data),
                "min": min(data),
                "median": statistics.median(data),
                "max": max(data),
                "seconds": sum(data),
                "in_target": sum(30 <= v <= 90 for v in data),
            }
    groups = {}
    for name, g in state["groups"].items():
        groups[name] = {
            k: g[k]
            for k in ("status", "stage", "arms", "history", "observations", "error")
        }
        groups[name]["hash"] = g["cfg"]["hash"]
    dt = state["updated"] - state["started"]
    out = {
        "at": datetime.fromtimestamp(state["updated"]).isoformat(),
        "elapsed": dt,
        "completed": state["completed"],
        "batch": state["batch"],
        "spent": state["spent"],
        "phases": stages,
        "workers": len({x["rank"] for x in ends}),
        "failures": sum(x["kind"] == "finish" and x["error"] is not None for x in rows),
        "groups": groups,
    }
    write(HERE / "results" / "snapshot.json", out)
    write(HERE / "results" / "frontier.json", baseline())
    print(out["at"], out["completed"], out["workers"], stages)


if __name__ == "__main__":
    report()
