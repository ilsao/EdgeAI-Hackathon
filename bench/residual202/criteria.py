"""Post-lock checks on the same 1,833 serialized objects and 2,088 scores."""

import json
from pathlib import Path

from compare192 import load

HERE = Path(__file__).resolve().parent
OLD = HERE.parent / "spectrum197"


def read(folder, file):
    return json.loads((folder / "results" / (file + ".json")).read_bytes())


def sizes(folder):
    audit = read(folder, "audit")
    version = audit["version"]
    external = read(folder, audit["validation"] + "-audit")
    assert external["locks"] == {version: audit["checksums"]}
    out = {}
    for name, rows in external["packets"].items():
        for row in rows:
            key = name, tuple(sorted(row["bf16"]["answers"]))
            assert key not in out
            out[key] = row["raw"], row[version]["size"]
    for (i, mode), row in load(audit["longbench"]).items():
        assert row["lock"] == audit["checksums"]
        out["longbench_" + mode, i] = row["raw"], row["versions"]["test"]["size"]
    risk = read(folder, "risk")
    assert sum(raw for raw, s in out.values()) == risk["raw"]
    assert sum(s for raw, s in out.values()) == risk["size"]
    assert len(out) == 1833
    return out, risk


def main():
    new, n = sizes(HERE)
    old, o = sizes(OLD)
    assert set(new) == set(old) and all(new[k][0] == old[k][0] for k in new)
    report = {
        "ratio": n["ratio"],
        "prior_ratio": o["ratio"],
        "packets": len(new),
        "bytes_changed": sum(new[k] != old[k] for k in new),
        "raw": n["raw"],
        "serialized": n["size"],
    }
    report["same_or_higher_rate"] = n["size"] <= o["size"]
    report["meets_floor"] = n["ratio"] >= 175 and n["minimum"] >= 175
    report["peak_seconds"] = max(
        n["external_total_s"]["max"], *(x["max"] for x in n["timings"].values())
    )
    report["under_60_h200"] = report["peak_seconds"] < 60
    comparison = read(HERE, "versus-spectrum197")
    history = read(HERE, "history")["groups"]
    a = read(HERE, "audit")
    b = read(OLD, "audit")
    metrics = {}
    delayed = ["quality_delayed", "ruler", "longbench_delayed"]
    prompt = ["quality_prompt", "longbench_prompt"]
    for key in delayed + prompt:
        row = comparison[key + "_lb" if key.startswith("longbench_") else key]
        metrics[key] = {
            "difference_pp": a[key]["performance"] - b[key]["performance"],
            "vs_best_pp": history[key]["difference_pp"],
            "higher": row["higher"],
            "lower": row["lower"],
            "n": row["n"],
        }
    report["validation"] = metrics
    assert sum(q["n"] for q in metrics.values()) == 2088
    report["agnostic_improved"] = all(metrics[k]["difference_pp"] > 0 for k in delayed)
    report["agnostic_beats_historical"] = all(
        metrics[k]["vs_best_pp"] > 0 for k in delayed
    )
    report["aware_preserved"] = all(metrics[k]["difference_pp"] >= 0 for k in prompt)
    report["aware_scores_identical"] = all(
        metrics[k]["higher"] + metrics[k]["lower"] == 0 for k in prompt
    )
    report["all_beat_historical"] = all(q["vs_best_pp"] > 0 for q in metrics.values())
    report["local_promotion"] = (
        report["agnostic_beats_historical"]
        and report["aware_preserved"]
        and report["meets_floor"]
        and report["under_60_h200"]
    )
    print(report)
    (HERE / "results/criteria.json").write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    main()
