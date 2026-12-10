import json

import torch
from common import ROOT, WORK


def scores(run, variant, ids):
    selected = {}
    for shard in range(8):
        records = json.loads((WORK / run / str(shard) / "results.json").read_text())
        for row in records:
            if row["variant"] == variant:
                assert row["id"] not in selected
                selected[row["id"]] = row
    assert set(selected) == ids and len(ids) == 100
    return selected


ids = {r["id"] for r in json.loads((ROOT / "bench/samples.json").read_text())}
full = scores("evaluate", "full", ids)
previous = scores("evaluate", "int4", ids)
control = scores("bilingual", "int4", ids)
candidate = scores("bilingual", "bilingual", ids)
for key in ids:
    assert candidate[key]["raw"] == full[key]["raw"]
    assert candidate[key]["length"] == full[key]["length"]

assets = [
    torch.load(ROOT / folder / "assets.pt", weights_only=True)
    for folder in ("compresskv_kivi", "compresskv_kivi_bilingual")
]
assert torch.equal(assets[0]["weights"], assets[1]["weights"])
swaps = [
    len(set(a.tolist()) - set(b.tolist()))
    for a, b in zip(assets[0]["heads"], assets[1]["heads"])
]
lines = [
    "# Bilingual retrieval-head calibration",
    "",
    (
        f"Changed {sum(swaps)} of 144 head selections across {sum(n > 0 for n in swaps)} of 36 layers. "
        "Both arms use identical per-layer token budgets, INT4 grouping and prompt prefills."
    ),
    "",
    f"The rerun reproduced {sum(control[i]['prediction'] == previous[i]['prediction'] for i in ids)}/100 original INT4 predictions.",
    "",
    "| Task | N | English Performance | Bilingual Performance | Change | Ratio |",
    "|---|---:|---:|---:|---:|---:|",
]


def perf(records, keys, denominator):
    return (
        100 * sum(records[k]["score"] for k in keys) / denominator
        if denominator
        else float("nan")
    )


for task in ["All"] + sorted({r["task"] for r in full.values()}):
    keys = sorted(k for k in ids if task == "All" or full[k]["task"] == task)
    denominator = sum(full[k]["score"] for k in keys)

    base, new = perf(control, keys, denominator), perf(candidate, keys, denominator)
    ratio = sum(full[k]["raw"] for k in keys) / sum(candidate[k]["bytes"] for k in keys)
    lines.append(
        f"| {task} | {len(keys)} | {base:.2f} | {new:.2f} | {new - base:+.2f} | {ratio:.2f}× |"
    )
slowest = max(r["seconds"] for r in candidate.values())
lines.extend(
    [
        "",
        (
            f"Longest bilingual H200 sample: {slowest:.2f} s. "
            f"Samples above 60 s: {sum(r['seconds'] > 60 for r in candidate.values())}."
        ),
        "The two archive names differ in length. Reported ratios use measured on-disk sizes including ZIP entry names.",
        "This local harness uses the first greedy token from full prefill for both arms.",
    ]
)
(ROOT / "bench/bilingual-results.md").write_text("\n".join(lines) + "\n")
