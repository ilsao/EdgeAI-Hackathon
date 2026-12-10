import json

import numpy as np
from common import ROOT, WORK
from result_rows import load


def main():
    ids = {r["id"] for r in json.loads((ROOT / "bench/samples.json").read_text())}
    full = load("evaluate", "full", ids)
    p50 = load("packed", "P50", ids)
    lock = json.loads((WORK / "channel_calibration/locked.json").read_text())
    arms = {"P50": p50}
    arms.update({name: load("channels", name, ids) for name in lock["recipes"]})
    denom = sum(r["score"] for r in full.values())
    budget = sum(r["bytes"] for r in p50.values())
    raw = sum(r["raw"] for r in full.values())
    tasks = sorted({r["task"] for r in full.values()})
    rng = np.random.default_rng(42)
    sample = np.zeros((10000, len(arms) + 1))
    for task in tasks:
        keys = sorted(k for k in ids if full[k]["task"] == task)
        scores = np.array(
            [
                [full[k]["score"]] + [rows[k]["score"] for rows in arms.values()]
                for k in keys
            ]
        )
        sample += scores[rng.integers(len(keys), size=(len(sample), len(keys)))].sum(1)
    perf = 100 * sample[:, 1:] / sample[:, :1]
    lines = [
        "# Kitty and MixKVQ with the frozen D selector",
        "",
        "P50 uses the historical packed run. Six new arms retain the same 5% of positions per head, use 32 queries, eight bf16 tail positions, 64-position key pages, 64-channel value groups and level-1 DEFLATE. Channel indices, partial-page padding, affine parameters and outer torch.save overhead are counted.",
        "",
        "| Arm | Score rule | K channels BF16 / INT4 / INT2 | V bits | Calibration bytes Δ | Eval bytes | Eval bytes Δ | Ratio | Performance | Δ vs P50 [95% paired interval] | Max H200 s | >60 s |",
        "|---|---|---|---:|---:|---:|---:|---:|---:|---|---:|---:|",
    ]
    for j, (name, rows) in enumerate(arms.items()):
        assert all(
            r["raw"] == full[k]["raw"] and r["length"] == full[k]["length"]
            for k, r in rows.items()
        )
        method, bf, four, vb = lock["recipes"].get(name, ["uniform", 0, 128, 4])
        width = sum(r["bytes"] for r in rows.values())
        total = sum(r["score"] for r in rows.values())
        diff = 100 * (total - sum(r["score"] for r in p50.values())) / denom
        low, high = np.percentile(perf[:, j] - perf[:, 0], [2.5, 97.5])
        m = lock["matched_bytes"].get(name)
        dev = f"{100 * (m / lock['target'] - 1):+.2f}%" if m else "—"
        lines.append(
            f"| {name} | {method} | {bf}/{four}/{128 - bf - four} | {vb} | {dev} | {width:,} | {100 * (width / budget - 1):+.2f}% | {raw / width:.2f}× | {100 * total / denom:.2f} | {diff:+.2f} [{low:+.2f}, {high:+.2f}] | {max(r['seconds'] for r in rows.values()):.2f} | {sum(r['seconds'] > 60 for r in rows.values())} |"
        )
    for seed_name, other_name in [("KIT", "HYB"), ("KMT", "HMT")]:
        j = list(arms).index(other_name)
        i = list(arms).index(seed_name)
        low, high = np.percentile(perf[:, j] - perf[:, i], [2.5, 97.5])
        diff = (
            100
            * sum(
                arms[other_name][k]["score"] - arms[seed_name][k]["score"] for k in ids
            )
            / denom
        )
        lines.extend(
            [
                "",
                f"{other_name} − {seed_name} (score rule only): {diff:+.2f} [{low:+.2f}, {high:+.2f}].",
            ]
        )
    matches = 0
    for sh in range(8):
        for path in (WORK / "channels" / str(sh)).glob("*.json"):
            if path.stem not in ids:
                continue
            before = json.loads((WORK / "packed" / str(sh) / path.name).read_text())
            matches += before["first"] == json.loads(path.read_text())["first"]
    lines.extend(
        [
            "",
            f"Prefill first-token agreement with historical P50: {matches}/100. Bootstrap: 10,000 within-task paired resamples. Task scores below use the full-KV denominator; a dash indicates a zero denominator.",
            "",
            "| Task | N | " + " | ".join(arms) + " |",
            "|---|---:|" + "---:|" * len(arms),
        ]
    )
    for task in tasks:
        keys = [k for k in ids if full[k]["task"] == task]
        base = sum(full[k]["score"] for k in keys)
        ratios = [
            f"{100 * sum(rows[k]['score'] for k in keys) / base:.2f}" if base else "—"
            for rows in arms.values()
        ]
        lines.append(f"| {task} | {len(keys)} | " + " | ".join(ratios) + " |")
    (ROOT / "bench/channel-results.md").write_text("\n".join(lines) + "\n")
    (ROOT / "bench/channel-recipes.json").write_text(
        json.dumps({k: v for k, v in lock.items() if k != "grid_bytes"}, indent=2)
        + "\n"
    )


if __name__ == "__main__":
    main()
