"""Freeze the two encoder paths using only dev results."""

import json

from make import HERE


def get(stage):
    return json.loads((HERE / "results" / (stage + ".json")).read_text())


def main():
    a = get("augmented")
    b = get("bridge")
    assert a["den"] == b["den"] and a["arms"]["wide"] == b["arms"]["wide"]
    c = get("cascade")
    assert (
        c["performance"]["cascade"] > c["extended"]["perf"]
        and c["equal"] > 0.6583
        and c["n"] == 240
    )
    names = ["equal", "paired", "student", "damped"]
    arms = a["arms"] | b["arms"]
    ref = arms["wide"]
    usable = [
        n
        for n in names
        if arms[n]["cost"] < ref["cost"]
        and arms[n]["correct"] >= ref["correct"] - 1
        and all(x >= y for x, y in zip(arms[n]["score"], ref["score"]))
    ]
    improved = [n for n in usable if arms[n]["correct"] > ref["correct"]]
    winner = min(improved or usable, key=lambda n: arms[n]["cost"])
    d = {
        "direct": "cascade",
        "delayed": winner,
        "both": improved,
        "eligible": usable,
        "jobs": [a["job"], b["job"], c["jobs"]],
        "metrics": {n: arms[n] for n in names + ["wide"]},
    }
    with (HERE / "selection.json").open("x") as output:
        output.write(json.dumps(d, indent=2, allow_nan=False) + "\n")
    print(winner, arms[winner])


if __name__ == "__main__":
    main()
