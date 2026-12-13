"""Select once from development metrics only."""

import json

from fd import HERE


def get(name):
    return json.loads((HERE / "results" / (name + ".json")).read_bytes())


def main():
    trials = get("widths")
    cross = get("align")
    actual = get("answers-risk")["data"]
    direct = get("refine")
    risk = get("refine-risk")["data"]["refine"]
    assert (
        direct["n"] == 240
        and direct["ratio"] >= 185
        and risk["performance"] >= 99
        and risk["below95"] <= 0.01
    )
    names = ["weak", "wide", "lean"]
    leader = max(trials["race"][k]["correct"] for k in names)
    ref = min(trials["loss"][k] for k in names)
    extra = [
        k
        for k in cross["loss"]
        if k != "fit176"
        and cross["race"][k]["correct"] >= leader
        and cross["loss"][k] <= ref
        and cross["delayed"][k]["metrics"][0]
        < trials["delayed"]["fit176"]["metrics"][0]
    ]

    def cost(k):
        stats = actual[k]
        return (
            (leader - trials["race"][k]["correct"]) * 0.01
            + trials["loss"][k]
            + 0.75 * stats["below95"]
            - 0.02 * stats["performance"]
        )

    costs = {k: cost(k) for k in names}
    k = min(names, key=cost)
    cfg = {
        "delayed": k,
        "direct": "refine",
        "more": extra,
        "cost": costs,
        "cross": cross["jobs"],
        "dev_direct": direct["jobs"],
        "dev_delayed": trials["jobs"],
    }
    print(cfg)
    (HERE / "selection.json").write_text(json.dumps(cfg, indent=2) + "\n")


if __name__ == "__main__":
    main()
