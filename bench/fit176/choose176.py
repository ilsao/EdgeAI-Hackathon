"""Select on development panels only."""

import json
from pathlib import Path

HERE = Path(__file__).resolve().parent


def report(job):
    return json.loads((HERE / "results" / (str(job) + ".json")).read_bytes())


def rank(data, final=False):
    race = data["race"]["results"]
    lb = data["delayed"]["results"]
    ref = "project175"

    def terms(key):
        r, b = race[key]["mean"], lb[key]["mean"]
        return (r[0], 1 - r[1], 1 - r[2], b[0], 1 - b[2])

    def loss(key):
        return sum(
            w * a / b
            for w, a, b in zip((0.15, 0.15, 0.3, 0.25, 0.15), terms(key), terms(ref))
        )

    methods = [k for k in lb if k != ref]
    table = {k: loss(k) for k in methods}
    if final:
        methods = [
            k
            for k in methods
            if race[k]["right"] >= race[ref]["right"]
            and lb[k]["mean"][0] <= 1.03 * lb[ref]["mean"][0]
            and table[k] <= 0.99
        ]
    best = min(methods, key=loss) if methods else ref
    return {"selected": best, "losses": table}


def pilot():
    return {k: rank(report(job)) for k, job in [("broad", 1023011), ("pair", 1023032)]}


def final_choice(job):
    data = report(job)
    assert all(data[k]["n"] == 240 for k in ("race", "delayed", "prompt"))
    delay = rank(data, True)
    direct = data["prompt"]["results"]
    orig, online = direct["project175"]["mean"], direct["online"]["mean"]
    enabled = online[0] < orig[0] and online[2] >= orig[2]
    return {"job": str(job), "pilot": pilot(), "delayed": delay, "online": enabled}
