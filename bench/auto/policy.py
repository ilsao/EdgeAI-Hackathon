"""Independent asynchronous rungs over fixed, disjoint portions of the same dev set."""

import math
import statistics

from poolio import freeze

SIZES = (6, 48, 192, 592)
WEIGHT = {"explore": 5, "exploit": 5, "confirm": 4, "risk": 2}


def chunks(plan, stage, narms):
    start = SIZES[stage - 1] if stage else 0
    keys = plan["order"][start : SIZES[stage]]

    def cost(k):
        return max(2.0, plan["meta"][k]["cost"] * narms / 4 + 1.5)

    if stage == 0:
        return [([k], cost(k)) for k in keys]
    # Greedy longest-first bin packing. A very long document gets its own task.
    bins = []
    for k in sorted(keys, key=cost, reverse=True):
        t = cost(k)
        for row in bins:
            if row[1] + t <= 56 and len(row[0]) < 16:
                row[0].append(k)
                row[1] += t
                break
        else:
            bins.append([[k], t])
    return bins


def assess(rows):
    diff = []
    err = []
    total = {}
    for key in "lrq":
        a = [r["score"] for r in rows if r["key"][0] == key]
        score, control, bf = map(sum, zip(*(r[:3] for r in a), strict=True))
        den = max(1.0, bf)
        d = [100 * (r[0] - r[1]) * len(a) / den for r in a]
        diff.append(sum(d) / len(a))
        err.append(statistics.variance(d) / len(a) if len(a) > 1 else 0.0)
        total[key] = {
            "n": len(a),
            "score": score,
            "control": control,
            "base": bf,
            "pp": diff[-1],
        }
        if key == "q":
            total[key]["format"] = sum(r[3] + r[4] for r in a)
    return {
        "delta": sum(diff) / 3,
        "se": math.sqrt(sum(err)) / 3,
        "groups": total,
        "min_ratio": min(x["raw"] / x["bytes"] for x in rows),
        "ratio": sum(x["raw"] for x in rows) / sum(x["bytes"] for x in rows),
        "peak": max(r["peak"] for r in rows),
        "max_cost": max(r["extra"] + r["shared"] for r in rows),
    }


def promote(stage, metrics, control=False):
    valid = {
        k: m
        for k, m in metrics.items()
        if m["min_ratio"] >= 175 and m["peak"] < 30.01 and m["max_cost"] < 60
    }
    if control:
        assert all(
            all(abs(v["pp"]) < 1.0e-6 for v in x["groups"].values())
            for x in metrics.values()
        ), "control mismatch"
        return []
    if stage == 0:
        return sorted(valid)
    if stage == 3:

        def qualified(v):
            pp = [a["pp"] for a in v["groups"].values()]
            return (
                min(pp) >= -1.0
                and sum(x >= -1e-9 for x in pp) >= 2
                and v["delta"] > 1e-8
                and v["groups"]["q"]["format"] >= 0
            )

        eligible = [k for k in valid if qualified(valid[k])]
        return sorted(eligible, key=lambda k: valid[k]["delta"], reverse=True)[:1]

    # Retain a candidate with uncertain but plausible upside. Small samples are noisy.
    def upper(k):
        return valid[k]["delta"] + 0.65 * min(6.0, valid[k]["se"])

    alive = [k for k in valid if upper(k) > -3.0]
    if not alive:
        return []
    best = max(alive, key=lambda k: (valid[k]["delta"], valid[k]["ratio"], k))
    picks = [best]
    if stage == 1 and len(alive) > 1:
        picks.append(max((k for k in alive if k != best), key=upper))
    return picks


def pick(queue, spent, now, learned):
    levels = {t["category"] for t in queue}
    category = min(levels, key=lambda k: (spent[k] / WEIGHT[k], k))

    def score(t):
        age = max(0.0, now - t["created"])
        if not learned:
            return (age, t["cost"])
        gain = t["expected"] + 0.65 * t["sigma"] + 0.25 * t["novelty"]
        return (gain / max(1.0, t["cost"]) + 0.0003 * age, t["cost"])

    return max((t for t in queue if t["category"] == category), key=score)


def tasks(cfg, plan, arms, stage, now, last):
    group = cfg["name"]
    data = {"hash": cfg["hash"], "code": cfg["code"], "arms": arms}
    result = []
    for keys, cost in chunks(plan, stage, len(arms)):
        info = {
            "stage": stage,
            "families": {group: data},
            "keys": keys,
            "plan": plan["sha"],
        }
        expected = (
            max((last[k]["delta"] for k in arms), default=cfg["expected"])
            if last
            else cfg["expected"]
        )
        sigma = (
            max((last[k]["se"] for k in arms), default=cfg["sigma"])
            if last
            else cfg["sigma"]
        )
        result.append(
            {
                **info,
                "id": freeze(info),
                "group": group,
                "category": cfg["category"] if stage < 2 else "confirm",
                "cost": cost,
                "expected": expected,
                "sigma": sigma,
                "novelty": cfg["novelty"],
                "created": now,
                "tries": 0,
            }
        )
    return result
