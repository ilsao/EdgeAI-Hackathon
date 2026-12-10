"""Summarize group D experiments on matched LongBench examples."""

import json
import sys

import numpy as np
from common import ROOT, WORK
from result_rows import load

arms = ("D05", "B05", "W05", "G05", "G04", "D08", "D12")
manifest = json.loads((ROOT / "bench/samples.json").read_text())
ids = {r["id"] for r in manifest}
full = load("evaluate", "full", ids)
old_d = load("scale", "D", ids)
modes = {"frontier": arms}
if "--all" in sys.argv or "--packed" in sys.argv:
    modes["frontier3"] = ("Q63", "Q80", "H50", "H63", "D55", "W55")
if "--packed" in sys.argv:
    modes["packed"] = ("P50", "P55", "P60")
arms = tuple(arm for variants in modes.values() for arm in variants)
runs = {a: load(mode, a, ids) for mode, variants in modes.items() for a in variants}
lossless = {}
for mode in modes:
    if mode == "packed":
        continue
    seen = set()
    for shard in range(8):
        measured = json.loads((WORK / mode / str(shard) / "lossless.json").read_text())
        assert not seen.intersection(measured)
        seen.update(measured)
        for key, sizes in measured.items():
            lossless.setdefault(key, {}).update(sizes)
    assert seen == ids
assert set(lossless) == ids
for key in ids:
    assert all(
        rs[key]["length"] == full[key]["length"] and rs[key]["raw"] == full[key]["raw"]
        for rs in runs.values()
    )
    assert (
        runs["D05"][key]["bytes"]
        == runs["W05"][key]["bytes"]
        == runs["G05"][key]["bytes"]
    )

tasks = sorted({r["task"] for r in full.values()})
keys_by_task = {
    task: sorted(k for k in ids if full[k]["task"] == task) for task in tasks
}
# Resample matched question scores within each task, holding the task mix fixed.
rng = np.random.default_rng(42)
bootstrap = np.zeros((10000, len(arms) + 1))
for keys in keys_by_task.values():
    scores = np.array(
        [[full[k]["score"]] + [runs[a][k]["score"] for a in arms] for k in keys]
    )
    bootstrap += scores[rng.integers(len(keys), size=(len(bootstrap), len(keys)))].sum(
        axis=1
    )
boot_performance = 100 * bootstrap[:, 1:] / bootstrap[:, :1]
raw = sum(r["raw"] for r in full.values())
baseline = sum(r["score"] for r in full.values())
lines = [
    "# Fixed D calibration · retention, selection and precision",
    "",
    (
        "D05 is the original INT4 5% compressor. B05 keeps its selections in bf16. "
        "W05 retains 5% and selects shared positions using the last 32 queries. "
        "G05/G04 select positions separately for each KV head using that head's four query heads, "
        "weighting D's calibrated heads four times as heavily; retention is 5%/4%. "
        "D08/D12 use the original INT4 compressor at 8%/12%. All preserve the last eight positions."
    ),
    "",
    f"{sum(runs['D05'][k]['prediction'] == old_d[k]['prediction'] for k in ids)}/100 D05 predictions match the previous D run.",
    "Performance uses the sum of the 100 full-cache scores as denominator. All arms share the first token from full prefill and use original RoPE positions. Runtime is on H200.",
    "",
    "| Arm | Serialized ratio | Performance | Δ vs D05 [paired 95% interval] | Max s | Lossless ratio |",
    "|---|---:|---:|---:|---:|---:|",
]
if "frontier3" in modes:
    lines[3:3] = [
        "",
        (
            "Q63/Q80 use the original selector with real three-bit packing, at 6.3%/8% retention. "
            "H50/H63 apply the per-KV-head 32-query selector with three-bit packing at 5%/6.3%. "
            "D55/W55 use original/wider shared selection at 5.5% and four bits."
        ),
    ]
if "packed" in modes:
    exact = sum(
        runs["P50"][key]["prediction"] == runs["G05"][key]["prediction"] for key in ids
    )
    lines[3:3] = [
        "",
        (
            "P50/P55/P60 exercise the standalone per-head 32-query INT4 submission at 5%, 5.5% and 6%, "
            "with the DEFLATE wrapper included in its measured serialized ratio and runtime. "
            f"P50 reproduced {exact}/100 unwrapped G05 predictions."
        ),
    ]
control = sum(r["score"] for r in runs["D05"].values())
for j, arm in enumerate(arms):
    rows = runs[arm]
    ratio = raw / sum(r["bytes"] for r in rows.values())
    score = sum(r["score"] for r in rows.values())
    low, high = np.percentile(
        boot_performance[:, j] - boot_performance[:, 0], [2.5, 97.5]
    )
    loss = (
        "—"
        if arm == "B05" or arm in modes.get("packed", ())
        else f"{raw / sum(v[arm][0] for v in lossless.values()):.2f}×"
    )
    lines.append(
        f"| {arm} | {ratio:.2f}× | {100 * score / baseline:.2f} | {100 * (score - control) / baseline:+.2f} [{low:+.2f}, {high:+.2f}] | {max(r['seconds'] for r in rows.values()):.2f} | {loss} |"
    )
lines += [
    "",
    "The lossless column measures a separately round-tripped DEFLATE level-1 wrapper including the outer torch.save container. Its time is excluded from Max s.",
    "",
    "| Task | N | " + " | ".join(arms) + " |",
    "|---|---:|" + "---:|" * len(arms),
]
for task, keys in keys_by_task.items():
    denominator = sum(full[k]["score"] for k in keys)
    values = [
        f"{100 * sum(runs[a][k]['score'] for k in keys) / denominator:.2f}"
        if denominator
        else "—"
        for a in arms
    ]
    lines.append(f"| {task} | {len(keys)} | " + " | ".join(values) + " |")
(ROOT / "bench/frontier-results.md").write_text("\n".join(lines) + "\n")
