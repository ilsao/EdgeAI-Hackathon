"""Verify completion of both QuALITY modes and the separate RULER regression test."""

import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "fresh174"))
from report import paired, samples
from validation import DIGEST, HERE, STORE, locked, read


def stats(rows, ver):
    n, b, c = samples(rows, ("bf16", ver))
    valid = b > 0
    return {
        "n": len(rows),
        "docs": len({a["doc"] for a in rows}),
        "bf16": float(b[0]),
        "compressed": float(c[0]),
        "bf16_score": 100 * b[0] / n[0],
        "score": 100 * c[0] / n[0],
        "performance": paired(100 * c[valid] / b[valid]),
        "invalid": sum(r["invalid"] for r in rows),
        "bf16_invalid": sum(r["bf16_invalid"] for r in rows),
        "wins": sum(r[ver] > r["bf16"] for r in rows),
        "losses": sum(r[ver] < r["bf16"] for r in rows),
    }


def rates(items, ver):
    def dist(arr):
        return {
            "mean": float(np.mean(arr)),
            "p95": float(np.percentile(arr, 95)),
            "max": max(arr),
        }

    tot = sum(x["raw"] for x in items)
    size = sum(x[ver]["size"] for x in items)
    return {
        "packets": len(items),
        "raw": tot,
        "size": size,
        "ratio": tot / size,
        "minimum": min(x["raw"] / x[ver]["size"] for x in items),
        "load_restore_s": dist([x[ver]["restore"] for x in items]),
        "compress_save_s": dist([x[ver]["compress"] for x in items]),
        "total_s": dist(
            [
                x["pre"] + x[ver]["compress"] + x[ver]["restore"] + a["decode"]
                for x in items
                for a in x[ver]["answers"].values()
            ]
        ),
        "peak_gib": max(max(x["encode_peak"], x["decode_peak"]) for x in items) / 2**30,
    }


def main(run):
    _, rows, ver, locks = locked()
    records = {r["id"]: r for r in rows}
    assert len(records) == 468
    todo = {("delayed", k) for k in records} | {
        ("prompt", k) for k, r in records.items() if not r["bucket"]
    }
    groups = defaultdict(list)
    packets = defaultdict(list)
    for i in range(16):
        shard = read(STORE / run / f"{i}.json")
        assert shard["plan_sha256"] == DIGEST and shard["models"] == locks
        for packet in shard["items"]:
            mode = packet["mode"]
            assert packet["raw"] == packet["n"] * 147456
            assert 0 < packet[ver]["size"] * 176.60 <= packet["raw"]
            bf = packet["bf16"]["answers"]
            cr = packet[ver]["answers"]
            assert set(bf) == set(cr) and len(cr)
            for k in cr:
                r = records[k]
                todo.remove((mode, k))
                assert r["shard"] == i
                assert packet["n"] == r["length" if mode == "prompt" else "cut"]
                assert packet["key"] == (k if mode == "prompt" else r["doc"])
                g = "ruler" if r["bucket"] else "quality_" + mode
                assert 0 <= bf[k]["score"] <= 1 and 0 <= cr[k]["score"] <= 1
                groups[g].append(
                    {
                        "id": k,
                        "doc": r["doc"],
                        "task": r["task"],
                        "bf16": bf[k]["score"],
                        ver: cr[k]["score"],
                        "invalid": cr[k].get("invalid", False),
                        "bf16_invalid": bf[k].get("invalid", False),
                        "hard": packet.get("hard", {}).get(k, 0),
                    }
                )
            packets[g].append(packet)
    assert not todo
    assert {k: len(v) for k, v in packets.items()} == {
        "quality_delayed": 85,
        "quality_prompt": 340,
        "ruler": 128,
    }
    report = {"job": run, "locks": locks, "plan": DIGEST}
    for label, rs in groups.items():
        result = stats(rs, ver)
        result["cost"] = rates(packets[label], ver)
        if label.startswith("quality"):
            assert len(rs) == 340
            result["hard"] = stats([r for r in rs if r["hard"]], ver)
        else:
            assert len(rs) == 128
            result["non_niah"] = stats(
                [r for r in rs if not r["task"].startswith("niah")], ver
            )
        report[label] = result
        print(label, result)
    report["all"] = rates([x for v in packets.values() for x in v], ver)
    print("all", report["all"])
    (HERE / "results" / f"{run}.json").write_text(
        json.dumps(report, indent=2, allow_nan=False) + "\n"
    )
    (HERE / "results" / f"{run}-audit.json").write_text(
        json.dumps(
            {"groups": groups, "packets": packets, "locks": locks, "plan": DIGEST},
            allow_nan=False,
        )
        + "\n"
    )


if __name__ == "__main__":
    assert sys.argv[1] == "report"
    main(sys.argv[2])
