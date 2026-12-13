"""Frozen score-only comparison with spectrum197, including a local 30-example sensitivity check."""

import json
import os
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
OLD = HERE.parent / "spectrum197"
sys.path.insert(0, str(HERE.parent / "fresh174"))
from report import paired, samples
from settings import JOB, read


def load(job):
    root = Path(os.environ["KV_WORK"]) / "rate174" / job
    return {
        (r["id"], r["mode"]): r for i in range(16) for r in read(root / f"{i}.json")
    }


def diff(rows):
    _, bf, old, new = samples(rows, ["bf16", "spectrum197", "residual202"])
    valid = bf > 0
    return {
        "n": len(rows),
        "base": float(bf[0]),
        "spectrum197": float(old[0]),
        "residual202": float(new[0]),
        "performance_difference_pp": paired(100 * (new - old)[valid] / bf[valid]),
        "higher": sum(x["residual202"] > x["spectrum197"] for x in rows),
        "lower": sum(x["residual202"] < x["spectrum197"] for x in rows),
    }


def study():
    audit = read(HERE / "results/audit.json")
    control = read(OLD / "results/audit.json")
    assert audit["version"] == "residual202" and control["version"] == "spectrum197"
    now = read(HERE / "results" / (audit["validation"] + "-audit.json"))
    then = read(OLD / "results" / (control["validation"] + "-audit.json"))
    assert now["plan"] == then["plan"]
    result = {"job": JOB, "plan": now["plan"]}
    for group, rows in now["groups"].items():
        matching = {x["id"]: x for x in then["groups"][group]}
        assert set(matching) == {x["id"] for x in rows}
        assert all(
            matching[x["id"]][k] == x[k] for x in rows for k in ["task", "bf16", "doc"]
        )
        result[group] = diff(
            [{**x, "spectrum197": matching[x["id"]]["spectrum197"]} for x in rows]
        )
    old = load(control["longbench"])
    data = load(audit["longbench"])
    assert set(data) == set(old) and len(data) == 1280
    assert all(
        data[k]["base"] == old[k]["base"]
        and data[k]["lock"] == audit["checksums"]
        and old[k]["lock"] == control["checksums"]
        for k in data
    )
    docs = sorted(k for k, m in old if m == "prompt")
    rng = np.random.default_rng(176604)
    idx = rng.random((20000, len(docs)), dtype=np.float32).argpartition(29, axis=1)[
        :, :30
    ]
    for mode in ["delayed", "prompt"]:
        for metric in ["lb", "contains", "exact"]:
            group = "longbench_" + mode + "_" + metric
            rows = []
            for k in docs:
                x = data[k, mode]
                rows.append(
                    {
                        "task": x["task"],
                        "doc": k,
                        "bf16": x["base"][metric],
                        "residual202": x["versions"]["test"]["score"][metric],
                        "spectrum197": old[k, mode]["versions"]["test"]["score"][metric],
                    }
                )
            result[group] = diff(rows)
            if metric == "exact":
                continue
            small = {}
            den = np.array([x["bf16"] for x in rows])[idx].sum(1)
            for name in ["spectrum197", "residual202"]:
                total = np.array([x[name] for x in rows])[idx].sum(1)
                pct = 100 * total[den > 0] / den[den > 0]
                small[name] = {
                    "n": len(pct),
                    "below95": float(np.mean(pct < 95)),
                    "p10": float(np.quantile(pct, 0.1)),
                    "p50": float(np.quantile(pct, 0.5)),
                }
            result[group]["local_30"] = small
    (HERE / "results/versus-spectrum197.json").write_text(
        json.dumps(result, indent=2, allow_nan=False) + "\n"
    )
    print(result)


if __name__ == "__main__":
    study()
