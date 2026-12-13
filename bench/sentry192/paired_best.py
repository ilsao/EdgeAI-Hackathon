"""Post-lock paired score comparison to the best historical point estimate per cohort."""

import json

from compare185 import HERE, load, paired, samples


def get(path):
    return json.loads((HERE / path).read_bytes())


def compare(records, v, old):
    _, base, x, y = samples(records, ["bf16", v, old])
    valid = base > 0
    return {
        "n": len(records),
        "reference": old,
        "previous": 100 * float(y[0] / base[0]),
        "current": 100 * float(x[0] / base[0]),
        "difference_pp": paired(100 * (x[valid] - y[valid]) / base[valid]),
        "higher": sum(a[v] > a[old] for a in records),
        "lower": sum(a[v] < a[old] for a in records),
    }


def main():
    meta = get("results/audit.json")
    v = meta["version"]
    groups = get("results/" + meta["validation"] + "-audit.json")["groups"]
    history = get("results/history.json")["groups"]
    results = {}
    for tag, current in groups.items():
        if tag == "ruler":
            old = "final"
            prior = [
                r
                for r in get("../fresh174/results/1021433-audit.json")["scores"]
                if r["group"] == tag
            ]
        else:
            old = "fit176" if tag == "quality_delayed" else "pool185"
            job = get("../" + old + "/results/audit.json")["validation"]
            prior = get("../" + old + "/results/" + job + "-audit.json")["groups"][tag]
        ref = {r["id"]: r for r in prior}
        assert len(ref) == len(current)
        assert all(
            a[k] == ref[a["id"]][k] for a in current for k in ("bf16", "doc", "task")
        )
        results[tag] = compare([{**r, old: ref[r["id"]][old]} for r in current], v, old)
    data = load(meta["longbench"])
    for mode in ("delayed", "prompt"):
        old = "focus188" if mode == "delayed" else "adaptive174"
        previous = load(
            get("../focus188/results/audit.json")["longbench"]
            if mode == "delayed"
            else "1021049"
        )
        assert set(data) == set(previous) and all(
            data[k]["base"] == previous[k]["base"] for k in data
        )
        rows = []
        for key, m in sorted(data):
            if m != mode:
                continue
            x, y = data[key, m], previous[key, m]
            rows.append(
                {
                    "doc": key,
                    "task": x["task"],
                    "bf16": x["base"]["lb"],
                    v: x["versions"]["test"]["score"]["lb"],
                    old: y["versions"]["test"]["score"]["lb"],
                }
            )
        results["longbench_" + mode] = compare(rows, v, old)
    for tag, item in results.items():
        assert (
            abs(item["current"] - meta[tag]["performance"]) < 1e-6
            and abs(item["previous"] - max(history[tag]["previous"].values())) < 1e-6
        )
    print(results)
    (HERE / "results" / "paired-best.json").write_text(
        json.dumps(results, indent=2, allow_nan=False) + "\n"
    )


if __name__ == "__main__":
    main()
