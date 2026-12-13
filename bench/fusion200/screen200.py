"""Apply the recorded screen using only frozen development summaries."""

import json
from pathlib import Path

HERE = Path(__file__).resolve().parent


def read(name):
    return json.loads((HERE / "results" / (name + ".json")).read_bytes())


def choose(dataset="reading", paired="paired", outfile="selection"):
    narrative = read(dataset)
    t = narrative["arms"]
    r = read(paired)["arms"]
    assert not any(read("overlap").values())
    assert narrative["n"] == 1120 and narrative["prefixes"] == 112
    result = {}
    for key in sorted(set(t) & set(r) - {"bf16", "consistent", "spectrum", "equal"}):
        q = t[key]
        p = r[key]
        delta = [
            x - y for x, y in zip(q["styles"], t["consistent"]["styles"], strict=True)
        ]
        diff = [
            q["performance"] - t["consistent"]["performance"],
            100 * (p["correct"] - r["consistent"]["correct"]) / 987.0,
            p["perf"][0] - r["consistent"]["perf"][0],
        ]
        criteria = {
            "long": q["correct"]
            >= max(t["consistent"]["correct"], t["spectrum"]["correct"]),
            "style": min(delta) >= -3,
            "RACE": p["correct"]
            >= min(r["consistent"]["correct"], r["equal"]["correct"]),
            "LB": diff[-1] >= -1.0,
            "mean": sum(diff) > 0,
            "bytes": min(p["ratio"], q["ratio"]) >= 185,
        }
        item = {
            "styles": delta,
            "pp": diff,
            "mean": sum(diff) / 3.0,
            "criteria": criteria,
            "eligible": all(criteria.values()),
        }
        result[key] = item
    assert result
    feasible = [k for k, v in result.items() if v["eligible"]]
    pick = (
        max(feasible, key=lambda k: (min(result[k]["styles"]) >= 0, result[k]["mean"]))
        if feasible
        else None
    )
    report = {"scores": result, "pick": pick}
    print(report)
    (HERE / (outfile + ".json")).write_text(
        json.dumps(report, indent=2, allow_nan=False) + "\n"
    )


if __name__ == "__main__":
    choose()
