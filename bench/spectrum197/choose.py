"""Use paired development aggregates only. A rejected arm never enters the build."""

import json
from pathlib import Path

HERE = Path(__file__).resolve().parent


def read(k):
    return json.loads((HERE / "results" / (k + ".json")).read_text())


def main():
    records = {}
    for tag in ("guard", "knn", "scales", "edge"):
        arms = read(tag)["arms"]
        base = arms["equal"]
        for name, z in arms.items():
            if name in ("equal", "wide"):
                continue
            ok = (
                z["correct"] >= base["correct"]
                and z["perf"][0] >= base["perf"][0]
                and z["cost"] <= base["cost"]
                and z["ratio"] >= 185.1
            )
            better = (
                z["correct"] > base["correct"]
                or z["perf"][0] > base["perf"][0]
                or z["cost"] < base["cost"]
            )
            records[tag + "." + name] = {
                "pass": ok and better,
                "correct": z["correct"],
                "lb": z["perf"][0],
                "cost": z["cost"],
            }
    accepted = [k for k in records if records[k]["pass"]]
    delayed = min(accepted, key=lambda k: records[k]["cost"]) if accepted else "equal"
    direct = {}
    for tag in ("retrieval", "lens", "phase"):
        arm = read(tag)
        assert arm["prompt"]["drift"] == arm["race"]["drift"] == 0
        for k, z in arm["race"]["arms"].items():
            if k == "prior":
                continue
            b = arm["prompt"]["arms"][k]
            direct[tag + "." + k] = {
                "pass": z["delta"] >= 0
                and b["delta"] >= 0
                and (z["delta"] > 0 or b["delta"] > 0),
                "race": z["delta"],
                "lb": b["delta"],
            }
    accepted = [k for k in direct if direct[k]["pass"]]
    choice = (
        max(
            accepted,
            key=lambda k: (
                direct[k]["lb"] > 0 and direct[k]["race"] > 0,
                direct[k]["race"],
                direct[k]["lb"],
            ),
        )
        if accepted
        else "prior"
    )
    streams = {}
    for key in ("multi",):
        rows = read(key)["cases"]
        assert len(rows) == 12 and all(x["before"] >= x["after"] for x in rows)
        streams[key] = {
            "before": sum(x["before"] for x in rows),
            "after": sum(x["after"] for x in rows),
            "saved": sum(x["saved"] for x in rows),
            "min": min(x["saved"] for x in rows),
            "max": max(x["saved"] for x in rows),
            "mean_enc": sum(x["encode"] for x in rows) / len(rows),
            "max_dec": max(x["decode"] for x in rows),
            "max_enc": max(x["encode"] for x in rows),
        }

    strategy = max(streams, key=lambda k: streams[k]["saved"])
    assert streams[strategy]["saved"] > 0
    cfg = {
        "delayed": delayed,
        "direct": choice,
        "stream": strategy,
        "streams": streams,
        "experiments": records,
        "prompts": direct,
        "validated_dev": True,
        "head": True,
        "head_job": "1026178",
        "traces": [
            "results/" + k + ".json"
            for k in (
                "guard",
                "knn",
                "knn-fit",
                "scales",
                "edge",
                "retrieval",
                "lens",
                "phase",
                "forest",
                "multi",
            )
        ],
    }
    print(delayed, choice, streams)
    assert not (HERE / "locked.json").exists()
    (HERE / "release.json").write_text(json.dumps(cfg, indent=2) + "\n")


if __name__ == "__main__":
    main()
