"""Post-lock sensitivity. Use only paired aggregate scores, never plain answers."""

import json
import os
from pathlib import Path

import numpy as np
from compare185 import load

HERE = Path(__file__).resolve().parent
NAMES = ["fit176", "spectrum197", "residual202"]


def read(name, path):
    return json.loads((HERE.parent / name / "results" / path).read_bytes())


def transitions(scores):
    valid = scores[:, 0] > 0
    score = scores[valid]
    rates = 100 * score[:, 1:] / score[:, :1]
    fail = rates < 95
    output = {
        "valid": int(valid.sum()),
        "below95": dict(zip(NAMES, fail.mean(0).tolist())),
    }
    for j, name in enumerate(NAMES[:-1]):
        improved = fail[:, j] & ~fail[:, -1]
        worse = ~fail[:, j] & fail[:, -1]
        output[name] = {
            "fail_to_pass": float(improved.mean()),
            "pass_to_fail": float(worse.mean()),
            "net_pass_pp": float(100 * (improved.mean() - worse.mean())),
            "both_fail": float((fail[:, j] & fail[:, -1]).mean()),
        }
    return output


def run():
    audits = [read(v, "audit.json") for v in NAMES]
    scores = [load(t["longbench"]) for t in audits]
    assert len(scores[0]) == 1280 and set(scores[0]) == set(scores[1]) == set(scores[2])
    ids = sorted(k for k, m in scores[0] if m == "prompt")
    rng = np.random.default_rng(176604)
    n = 20000
    index = rng.random((n, len(ids)), dtype=np.float32).argpartition(29, axis=1)[:, :30]
    order = rng.random((n, 30), dtype=np.float32).argsort(axis=1)
    result = {
        "job": os.environ["SLURM_ARRAY_JOB_ID"],
        "locks": {a["version"]: a["checksums"] for a in audits},
        "n": n,
        "metrics": {},
    }
    for metric in ["lb", "contains", "exact"]:
        table = []
        for mode in ("prompt", "delayed"):
            rows = []
            for k in ids:
                base = [s[k, mode]["base"][metric] for s in scores]
                assert min(base) == max(base)
                rows.append(
                    [base[0]]
                    + [s[k, mode]["versions"]["test"]["score"][metric] for s in scores]
                )
            table.append(rows)
        table = np.array(table)
        pairs = {}
        for d in (0, 8, 15, 22, 30):
            mask = (order < d).astype(np.int32)
            draws = table[mask, index].sum(1)
            t = transitions(draws)
            for name in NAMES[1:]:
                old = read(name, "risk.json")["mixed"][metric][str(d)]
                assert t["valid"] == old["valid"]
                for v in [name, NAMES[0]]:
                    assert t["below95"][v] == old[v]["below95"]
            pairs[str(d)] = t
        result["metrics"][metric] = pairs
    (HERE / "results/pass_transitions.json").write_text(
        json.dumps(result, indent=2, allow_nan=False) + "\n"
    )
    print(result["metrics"]["lb"]["15"])


if __name__ == "__main__":
    run()
