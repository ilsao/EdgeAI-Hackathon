import json

import numpy as np
import torch
from common import ROOT, WORK
from result_rows import load

ids = {r["id"] for r in json.loads((ROOT / "bench/samples.json").read_text())}
full = load("evaluate", "full", ids)
arms = {"A": load("bilingual", "int4", ids)}
arms.update({v: load("scale", v, ids) for v in "BCD"})
config = {
    "A": "24 English, direct lookup (existing paired control)",
    "B": "96 English, direct lookup, including A's 24 passages",
    "C": "96 English, 24 each: direct lookup, same-name distractor, paraphrase, two evidence spans",
    "D": "All 96 English passages from B plus 96 Chinese direct lookups",
}
base = torch.load(ROOT / "compresskv_kivi/assets.pt", weights_only=True)
lines = [
    "# Calibration size and diversity",
    "",
    "All arms use Qwen3-8B, 5% token retention, four retrieval heads per layer and the same 4-bit codec and layer budgets. Performance uses the same full-KV score denominator for all arms. A reuses the existing English control from job 1005796.",
    "",
    "| Arm | Calibration | Compression | Performance | Δ vs A | Max H200 s | Half-set overlap |",
    "|---|---|---:|---:|---:|---:|---:|",
]
base_total = sum(row["score"] for row in full.values())
scores = {}
for arm, rows in arms.items():
    overlap = "—"
    if arm != "A":
        asset = torch.load(
            ROOT / "calibration_variants" / arm / "assets.pt", weights_only=True
        )
        assert torch.equal(base["weights"], asset["weights"])
        overlap = (WORK / f"calibration-overlap-{arm}.txt").read_text() + "/144"
    assert all(
        rows[i]["length"] == full[i]["length"] and rows[i]["raw"] == full[i]["raw"]
        for i in ids
    )
    scores[arm] = 100 * sum(r["score"] for r in rows.values()) / base_total
    ratio = sum(r["raw"] for r in rows.values()) / sum(
        r["bytes"] for r in rows.values()
    )
    slow = max(r["seconds"] for r in rows.values())
    lines.append(
        f"| {arm} | {config[arm]} | {ratio:.2f}× | {scores[arm]:.2f} | {scores[arm] - scores['A']:+.2f} | {slow:.2f} | {overlap} |"
    )
lines += [
    "",
    f"B − A: {scores['B'] - scores['A']:+.2f}. C − B: {scores['C'] - scores['B']:+.2f}. D − B: {scores['D'] - scores['B']:+.2f}.",
    "",
    "D changes both language mix and sample count. Half-set overlap counts matching selected heads in disjoint, balanced halves of each calibration set.",
    "",
    "| Task | N | A | B | C | D |",
    "|---|---:|---:|---:|---:|---:|",
]
for task in sorted({r["task"] for r in full.values()}):
    subset = sorted(i for i in ids if full[i]["task"] == task)
    denominator = sum(full[i]["score"] for i in subset)
    values = [
        f"{100 * sum(rs[i]['score'] for i in subset) / denominator:.2f}"
        if denominator
        else "—"
        for rs in arms.values()
    ]
    lines.append(f"| {task} | {len(subset)} | " + " | ".join(values) + " |")
# Resample within tasks so the task mixture and pairings match this benchmark.
rng = np.random.default_rng(42)
totals = np.zeros((10000, 2))
for task in sorted({r["task"] for r in full.values()}):
    subset = sorted(k for k in ids if full[k]["task"] == task)
    pairs = np.array(
        [
            [arms["D"][k]["score"] - arms["B"][k]["score"], full[k]["score"]]
            for k in subset
        ]
    )
    indices = rng.integers(len(subset), size=(len(totals), len(subset)))
    totals += pairs[indices].sum(axis=1)
lo, hi = np.percentile(100 * totals[:, 0] / totals[:, 1], [2.5, 97.5])
lines.extend(
    [
        "",
        f"D − B paired bootstrap 95% interval: [{lo:+.2f}, {hi:+.2f}] Performance points (10,000 resamples stratified by task).",
    ]
)
same = 0
for n in range(8):
    for p in (WORK / "scale" / str(n)).glob("*.json"):
        if p.stem in ids:
            before = json.loads((WORK / "bilingual" / str(n) / p.name).read_text())
            same += json.loads(p.read_text())["first"] == before["first"]
lines.extend(
    [
        "",
        f"Historical A and the new runs agreed on {same}/100 prefill first tokens. B, C and D share the same prefill on each example. No held-out leaderboard score is implied.",
    ]
)
(ROOT / "bench/scale-results.md").write_text("\n".join(lines) + "\n")
