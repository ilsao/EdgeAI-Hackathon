"""Decide exclusively on the two fixed development panels."""

import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent


def choose(job):
    results = json.loads((HERE / "results" / f"{job}-full.json").read_bytes())
    assert results["shards"] == list(range(16))
    race = results["race"]
    delay = results["delayed"]
    prompt = results["prompt"]
    assert all(t["n"] == 1200 for t in race.values())
    assert all(t["n"] == 240 for t in [*delay.values(), *prompt.values()])
    assert all(
        t["lowest"] >= 185.1
        for g in (race, delay, prompt)
        for k, t in g.items()
        if k not in ("bf16", "fit176")
    )
    direct = prompt["feedback"]["metrics"]
    control = prompt["fit176"]["metrics"]
    assert direct[0] < control[0] and direct[2] >= control[2]

    def error(k):
        r = race[k]["metrics"]
        d = delay[k]["metrics"]
        return [r[0], 1 - r[1], 1 - r[2], d[0], 1 - d[2], 1 - d[3]]

    weights = [0.10, 0.10, 0.30, 0.20, 0.15, 0.15]
    table = {
        k: sum(w * x / v for w, x, v in zip(weights, error(k), error("fit176")))
        for k in delay
    }
    valid = [
        k
        for k in delay
        if k != "fit176"
        and race[k]["correct"] >= race["fit176"]["correct"]
        and delay[k]["metrics"][0] <= 1.05 * delay["fit176"]["metrics"][0]
    ]
    selected = min(valid or [k for k in delay if k != "fit176"], key=table.get)
    config = {
        "reserve": 16,
        "bonus": 0,
        "bonus_cap": 0,
        "credit": 78,
        "width": 32,
        "delayed": selected,
    }
    return {"job": str(job), "error": table, "eligible": valid, "config": config}


if __name__ == "__main__":
    result = choose(sys.argv[1])
    print(result)
    with (HERE / "selection.json").open("x") as out:
        out.write(json.dumps(result, indent=2) + "\n")
