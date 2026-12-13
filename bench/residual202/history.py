"""Score-only check against previous comparable cohorts, independent of candidate selection."""

import json
from pathlib import Path

HERE = Path(__file__).resolve().parent


def read(path):
    return json.loads((HERE.parent / path).read_bytes())


def audit():
    current = read("residual202/results/audit.json")
    groups = (
        "quality_delayed",
        "quality_prompt",
        "ruler",
        "longbench_delayed",
        "longbench_prompt",
    )
    results = {k: {} for k in groups}
    for version in (
        "response175",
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
        old = read(version + "/results/audit.json")
        for group in groups:
            assert abs(old[group]["base"] - current[group]["base"]) < 1.0e-6
            results[group][version] = old[group]["performance"]
    ext = read("fresh174/results/1021433.json")["main"]
    for group in groups[:3]:
        assert abs(ext[group]["bf16"]["sum"] - current[group]["base"]) < 1.0e-6
        for version in ("final", "balanced174"):
            results[group][version] = ext[group][version]["performance"]["estimate"]
    for version, job in [("adaptive174", "1021049"), ("balanced174", "1021224")]:
        old = read("rate174/results/" + job + ".json")
        for mode in ("delayed", "prompt"):
            assert old[mode]["n"] == 640
            results["longbench_" + mode][version] = old[mode]["arms"]["test"]["lb"][
                "performance"
            ]
    rows = {}
    for group, history in results.items():
        best = max(history, key=history.get)
        score = current[group]["performance"]
        rows[group] = {
            "residual202": score,
            "previous": history,
            "leader": best,
            "difference_pp": score - history[best],
            "vs_lift185": score - history["lift185"],
            "vs_fit176": score - history["fit176"],
            "ratio": current[group]["ratio"],
        }
    table = {
        "groups": rows,
        "all_strictly_higher": all(v["difference_pp"] > 0 for v in rows.values()),
        "all_above_175": all(v["ratio"] >= 175 for v in rows.values()),
        "all_at_least_96": all(v["residual202"] >= 96 for v in rows.values()),
    }
    print(table)
    (HERE / "results/history.json").write_text(
        json.dumps(table, indent=2, allow_nan=False) + "\n"
    )


if __name__ == "__main__":
    audit()
