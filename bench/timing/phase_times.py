"""Aggregate phase timing, independently of accuracy. No reading questions, answers or item-level scores."""

import json
import os
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent


def get(p):
    return json.loads(p.read_bytes())


def times(version):
    inputs = HERE.parent / version / "results"
    audit = get(inputs / "audit.json")
    expected = get(inputs / "risk.json")
    root = Path(os.environ["KV_WORK"])
    buckets = defaultdict(list)
    for i in range(16):
        for row in get(root / "rate174" / audit["longbench"] / f"{i}.json"):
            assert row["lock"] == audit["checksums"]
            v = row["versions"]["test"]
            buckets[row["mode"]].append(
                (
                    row["pre"],
                    v["compress"] + v["dump"],
                    v["load"] + v["restore"],
                    v["decode"],
                )
            )
        shard = get(root / "fresh174" / audit["validation"] / f"{i}.json")
        assert shard["models"] == {version: audit["checksums"]}
        for item in shard["items"]:
            info = item[version]
            buckets["external"].extend(
                (item["pre"], info["compress"], info["restore"], a["decode"])
                for a in info["answers"].values()
            )
    result = {
        "name": version,
        "source": audit["longbench"],
        "phases": ["pre", "compress_save", "load_restore", "decode"],
        "groups": {},
    }
    assert sorted(map(len, buckets.values())) == [640, 640, 808]
    for group, rows in buckets.items():
        a = np.array(rows)
        t = a.sum(-1)
        peak = (
            expected["external_total_s"]["max"]
            if group == "external"
            else expected["timings"][group]["max"]
        )
        assert abs(float(t.max()) - peak) < 1e-4
        result["groups"][group] = {
            "n": len(a),
            "mean": a.mean(0).tolist(),
            "p95": float(np.percentile(t, 95)),
            "max": float(t.max()),
            "at_max": a[t.argmax()].tolist(),
            "over": {s: int((t >= s).sum()) for s in (35, 40, 45, 50, 55, 60)},
            "worst_codec": float(a[:, 1:3].sum(-1).max()),
            "max_uniform_factor": float(60 / t.max()),
            "max_codec_factor_fixed_rest": float(
                ((60 - a[:, 0] - a[:, 3]) / a[:, 1:3].sum(-1)).min()
            ),
        }
    path = HERE / "results" / f"{version}.json"
    path.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    print(version, result)


if __name__ == "__main__":
    for name in sys.argv[1:]:
        times(name)
