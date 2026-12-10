import json

import numpy as np
import torch
from common import ROOT
from result_rows import load

ids = {r["id"] for r in json.loads((ROOT / "bench/samples.json").read_text())}
full = load("evaluate", "full", ids)
b = load("scale", "B", ids)
historical = load("scale", "D", ids)
d, e = (load("english192", variant, ids) for variant in "DE")
denom = sum(r["score"] for r in full.values())
lines = [
    "# Matched 192-passage calibration comparison",
    "",
    "The second batch uses the same seed, record numbers, evidence positions and distractor choices in English and Chinese. All arms use four heads per layer, 5% token retention and INT4.",
    "",
    "| Arm | Calibration | Performance | Compression | Max H200 seconds |",
    "|---|---|---:|---:|---:|",
]
for arm, desc, rows in [
    ("B", "96 English (historical)", b),
    ("D", "96 English + 96 Chinese (paired rerun)", d),
    ("E", "192 English (paired rerun)", e),
]:
    assert all(
        rows[k]["length"] == full[k]["length"] and rows[k]["raw"] == full[k]["raw"]
        for k in ids
    )
    perf = 100 * sum(r["score"] for r in rows.values()) / denom
    ratio = sum(r["raw"] for r in rows.values()) / sum(
        r["bytes"] for r in rows.values()
    )
    lines.append(
        f"| {arm} | {desc} | {perf:.2f} | {ratio:.2f}× | {max(r['seconds'] for r in rows.values()):.2f} |"
    )
assets = [
    torch.load(ROOT / "calibration_variants" / arm / "assets.pt", weights_only=True)
    for arm in "DE"
]
assert torch.equal(assets[0]["weights"], assets[1]["weights"])
assert all(d[k]["bytes"] == e[k]["bytes"] for k in ids)
overlap = sum(
    len(set(a) & set(b))
    for a, b in zip(*(item["heads"].tolist() for item in assets), strict=True)
)
rng = np.random.default_rng(42)
boot = np.zeros((10000, 2))
for task in sorted({r["task"] for r in full.values()}):
    keys = sorted(k for k in ids if full[k]["task"] == task)
    paired = np.array([(e[k]["score"] - d[k]["score"], full[k]["score"]) for k in keys])
    boot += paired[rng.integers(len(keys), size=(len(boot), len(keys)))].sum(axis=1)
lo, hi = np.percentile(100 * boot[:, 0] / boot[:, 1], [2.5, 97.5])
delta = 100 * sum(e[k]["score"] - d[k]["score"] for k in ids) / denom
lines.extend(
    [
        "",
        f"E − D: {delta:+.2f} Performance points; task-stratified paired bootstrap 95% interval [{lo:+.2f}, {hi:+.2f}] (10,000 resamples).",
        f"D and E selected {overlap}/144 of the same layer/head pairs. The D rerun exactly reproduced {sum(d[k]['prediction'] == historical[k]['prediction'] for k in ids)}/100 historical D predictions.",
        "All runs use the same full-KV denominator and first-token-from-prefill protocol. H200 timing excludes model loading.",
    ]
)
(ROOT / "bench/english192-results.md").write_text("\n".join(lines) + "\n")
