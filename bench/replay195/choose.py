"""Aggregate held-out task performance, calibration discrepancy and measured packet size."""

import json
import os
from pathlib import Path
from statistics import mean

import numpy as np

HERE = Path(__file__).resolve().parent


def data(name):
    return json.loads((HERE / "results" / (name + ".json")).read_bytes())


def telemetry():
    ranks = []
    skipped = 0
    tested = 0
    for i in range(16):
        lines = Path(f"logs/slurm/slurm-1026054-rank{i}.out").read_text().splitlines()
        counts = sum(line.startswith(("race ", "delayed ")) for line in lines)
        rows = json.loads(
            (
                Path(os.environ["KV_WORK"]) / "replay195" / "1026054" / f"{i}.json"
            ).read_bytes()
        )
        assert len(rows) == counts
        tested += counts
        previous = ""
        for line in lines:
            if line.startswith(("race ", "delayed ")) and not previous.startswith(
                "KL "
            ):
                tag, ix, n, _t = line.split()
                row = next(r for r in rows if r["tag"] == tag and r["ix"] == int(ix))
                assert row["n"] == int(n)
                assert len(set(row["cost"].values())) == 1
                assert len({str(m) for m in row["metrics"].values()}) == 1
                skipped += 1
            previous = line
        ranks.extend(
            [
                [float(x) for x in line.split()[1:]]
                for line in lines
                if line.startswith("KL ")
            ]
        )
    a = np.asarray(ranks)
    assert tested == 480 and a.shape == (tested - skipped, 4)
    return {
        "n": len(a),
        "skipped_no_rank": skipped,
        "before": float(a[:, 0].mean()),
        "after": float(a[:, 1].mean()),
        "lower": int((a[:, 1] < a[:, 0]).sum()),
        "peak": float(a[:, 3].max()),
    }


def choose():
    control = data("gradient")["arms"]["equal"]
    eligibility = []
    closest = []
    comparisons = ["replay", "prior", "metric", "gradient", "synthesis", "consensus"]
    for family in comparisons:
        group = data(family)
        assert group["n"] == 240 and group["arms"]["equal"] == control
        for name, arm in group["arms"].items():
            if name in ("wide", "equal"):
                continue
            if (
                arm["ratio"] >= 185.1
                and arm["correct"] >= control["correct"]
                and arm["score"][0] >= control["score"][0]
                and arm["cost"] <= control["cost"]
            ):
                eligibility.append((arm["cost"], family, name))
            if (
                arm["kl"] < control["kl"]
                and arm["correct"] >= control["correct"]
                and arm["score"][1] >= control["score"][1]
            ):
                closest.append([family, name])
    selected = min(eligibility) if eligibility else (control["cost"], None, "equal")
    h = data("head")
    assert h["n"] == 240
    trial = h["head"]
    former = json.loads((HERE.parent / "factor193/results/rescue.json").read_text())
    keep = bool(
        trial["perf"] >= h["detail194"]["perf"]
        and h["drift"] == 0
        and (h["equal"] > former["equal"] or h["prefix"] > former["prefix"])
        and h["improved"] > 0
    )
    v = data("views")["policies"]
    m = data("multi")
    secondary = data("multi-detail")
    assert all(
        secondary[tag]["scores"] == m[tag]["scores"]
        and secondary[tag]["changed"] == m[tag]["changed"]
        for tag in ["race", "prompt"]
    )
    multi = bool(
        v["multi"]["first"] > v["context"]["first"]
        and v["multi"]["worse"] <= v["context"]["worse"]
        and all(
            m[k]["byte_drift"] == 0
            and m[k]["drift"] == 0
            and m[k]["scores"][-1] >= m[k]["scores"][-2]
            for k in ("race", "prompt")
        )
        and any(m[k]["better"] > m[k]["worse"] for k in ("race", "prompt"))
    )
    cases = data("stream")["cases"]
    assert len(cases) == 12
    saved = sum(x["saved"] for x in cases)
    result = {
        "calibration": telemetry(),
        "eligible": eligibility,
        "transfer": closest,
        "delayed": selected[-1],
        "head": keep,
        "head_job": h["jobs"],
        "multi": multi,
        "stream": saved > 0,
        "bytes": saved,
        "before": sum(x["before"] for x in cases),
        "after": sum(x["after"] for x in cases),
        "stream_encode_mean": mean(x["encode"] for x in cases),
        "stream_decode_mean": mean(x["decode"] for x in cases),
        "traces": [
            "results/" + name + ".json"
            for name in comparisons
            + ["head", "views", "multi", "multi-detail", "stream"]
        ],
        "validated_dev": bool(eligibility or keep or multi),
        "multi_job": m["job"],
    }
    print(result)
    (HERE / "selection.json").write_text(json.dumps(result, indent=2) + "\n")


if __name__ == "__main__":
    choose()
