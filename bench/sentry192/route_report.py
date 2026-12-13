"""Join fixed probe choices with the previously scored development packets."""

import json

import numpy as np
import splits
from probe_select import HERE, loc
from transfer_dev import loc as reference


def summarize(job):
    data = []
    labels = ["distribution", "states", "copy", "continuation", "choice", "ensemble"]
    for i in range(16):
        r = json.loads(loc(job, i).read_bytes())
        ref = json.loads(reference("1025771", i).read_bytes())
        for probe, old in zip(r, ref, strict=True):
            assert all(probe[k] == old[k] for k in ("n", "tag", "ix"))
            for name, ix in zip(labels, probe["index"], strict=True):
                used = probe["names"][ix]
                old["metrics"][name] = old["metrics"][used]
                old["cost"][name] = old["cost"][used]
            data.append({**old, **probe})
    race = [r for r in data if r["tag"] == "race"]
    lb = [r for r in data if r["tag"] == "delayed"]
    assert len(lb) == len(race) == len({r["id"] for r in lb}) == 240
    assert {r["id"] for r in lb} == {r["id"] for r in splits.manifest("dev")}
    rng = np.random.default_rng(176604)
    index = rng.random((20000, len(lb)), dtype=np.float32).argpartition(29, axis=1)[
        :, :30
    ]
    base = np.array([r["metrics"]["bf16"] for r in lb])
    den = base[index].sum(1)
    result = {"job": job, "n": len(lb), "den": base.sum(0).tolist(), "arms": {}}
    for name in race[0]["metrics"]:
        a = np.array([r["metrics"][name] for r in race]).reshape(-1, 4)
        s = np.array([r["metrics"][name] for r in lb])
        rate = 100 * s[index].sum(1) / np.where(den == 0, 1, den)
        tab = {
            "correct": int(a[:, 2].sum()),
            "agreement": float(a[:, 1].mean()),
            "out": int(a[:, 3].sum()),
            "kl": float(a[:, 0].mean()),
            "perf": (100 * s.sum(0) / base.sum(0)).tolist(),
            "score": s.sum(0).tolist(),
            "below95": (((rate < 95) & (den > 0)).sum(0) / (den > 0).sum(0)).tolist(),
            "ratio": sum(x["n"] * 147456 for x in lb)
            / sum(x["cost"][name] for x in lb),
        }
        result["arms"][name] = tab
    result["resources"] = {
        "peak": max(x["peak"] for x in data),
        "max": max(x["elapsed"] for x in data),
        "mean": sum(x["elapsed"] for x in data) / len(data),
    }
    result["routes"] = {
        k: {
            v: sum(x["names"][x["index"][i]] == v for x in data)
            for v in data[0]["names"]
        }
        for i, k in enumerate(labels)
    }
    for a in result["arms"].values():
        a["risk"] = float(np.dot(a["below95"], [0.25, 0.50, 0.25]))
        a["cost"] = a["risk"] + 0.4 * (1 - a["correct"] / 1200)
    print(result)
    (HERE / "results" / "development.json").write_text(
        json.dumps(result, indent=2, allow_nan=False) + "\n"
    )
