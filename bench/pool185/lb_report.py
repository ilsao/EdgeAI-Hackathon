"""Aggregate paired trials without loading prompts or labels."""

import json
import os
import sys
from pathlib import Path

import numpy as np

here = Path(__file__).resolve().parent
work = Path(os.environ["KV_WORK"]) / "rate174"


def summary(obs):
    x = np.asarray(obs, dtype=np.float64)
    return {
        k: round(float(v), 5)
        for k, v in zip(
            ("mean", "p50", "p95", "max", "min"),
            [x.mean(), *np.percentile(x, [50, 95, 100, 0])],
        )
    }


def paired(x, y):
    x, y = np.array(x), np.array(y)
    rng = np.random.default_rng(174321)
    z = []
    for _ in range(20):
        j = rng.integers(0, len(y), size=(500, len(y)))
        den = y[j].sum(1)
        z.extend((x[j].sum(1) / np.maximum(den, 1e-10))[den > 0])
    return {
        "pred": x.sum().item(),
        "base": y.sum().item(),
        "performance": 100 * x.sum().item() / y.sum().item() if y.sum() else None,
        "interval": np.percentile(np.array(z) * 100, [2.5, 97.5]).tolist()
        if z
        else None,
    }


def results(rows):
    raw = sum(r["raw"] for r in rows)
    out = {
        "n": len(rows),
        "raw": raw,
        "peak_GiB": max(r["peak"] for r in rows) / 2**30,
        "arms": {},
    }
    assert len({r["id"] for r in rows}) == len(rows)
    for name in rows[0]["versions"]:
        v = [r["versions"][name] for r in rows]
        total = sum(x["size"] for x in v)
        stats = {
            "size": total,
            "ratio": raw / total,
            "item_ratio": summary([r["raw"] / x["size"] for r, x in zip(rows, v)]),
        }
        assert stats["item_ratio"]["min"] >= 185.1
        for key in ("pre", "probe"):
            if key in rows[0]:
                stats[key] = summary([r[key] for r in rows])
        for key in (
            "compress",
            "dump",
            "load",
            "restore",
            "decode",
            "n_detail",
            "gains",
            "count",
            "mask",
        ):
            if key in v[0]:
                stats[key] = summary([x[key] for x in v])
        stats["total"] = summary(
            [
                r["pre"]
                + sum(x[k] for k in ("compress", "dump", "load", "restore", "decode"))
                for r, x in zip(rows, v)
            ]
        )
        for field in ("lb", "contains", "exact"):
            base = [r["base"][field] for r in rows]
            pred = [x["score"][field] for x in v]
            stats[field] = paired(pred, base)
            if "control" in rows[0]:
                control = [r["control"][field] for r in rows]
                stats[field]["delta"] = paired(np.array(pred) - control, base)
                stats[field]["control"] = paired(control, base)
        out["arms"][name] = stats
        print(
            name,
            {
                k: round(stats[k]["performance"], 3)
                if stats[k]["performance"] is not None
                else None
                for k in ("lb", "contains", "exact")
            },
            "ratio",
            round(stats["ratio"], 3),
            "min",
            stats["item_ratio"]["min"],
            "restore",
            stats["restore"]["mean"],
            "max",
            stats["restore"]["max"],
            "comp",
            stats["compress"]["mean"],
            "total max",
            stats["total"]["max"],
        )
    return out


if __name__ == "__main__":
    for job in sys.argv[1:]:
        rows = [
            item
            for i in range(16)
            for item in json.loads((work / job / f"{i}.json").read_bytes())
        ]
        assert all(r["lock"] == rows[0]["lock"] for r in rows)
        out = {
            "job": job,
            "report": os.environ["SLURM_ARRAY_JOB_ID"],
            "hashes": rows[0]["lock"],
        }
        for mode in sorted({r["mode"] for r in rows}):
            group = [r for r in rows if r["mode"] == mode]
            print(mode, len(group))
            out[mode] = results(group)
        (here / "results" / f"long-{job}.json").write_text(
            json.dumps(out, indent=2) + "\n"
        )
