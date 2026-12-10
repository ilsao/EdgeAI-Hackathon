import json
from collections import defaultdict

from common import ROOT, WORK

rows = json.loads((WORK / "manifest.json").read_text())
ids = {r["id"] for r in rows}
assert len(rows) == len(ids) == 100
groups = defaultdict(list)
for i in range(8):
    for r in json.loads((WORK / "evaluate" / str(i) / "results.json").read_text()):
        groups[r["variant"]].append(r)
assert set(groups) == {"full", "bf5", "int4", "bf15"}
baseline = {r["id"]: r["score"] for r in groups["full"]}
lines = [
    "# LongBench v1 · Qwen3-8B · H200",
    "",
    "Greedy decoding, thinking disabled. Each variant uses the same first token from full prefill. "
    "Scores use official LongBench task metrics. Runtime and allocated memory were measured on H200.",
    "",
    "full = original bf16, bf5 = CompressKV 5%, int4 = CompressKV + KIVI 5%, bf15 = CompressKV 1.5%.",
    "",
    "| Group | Variant | N | Ratio | Performance | Max seconds | Over 60 s | Peak allocated GiB |",
    "|---|---|---:|---:|---:|---:|---:|---:|",
]
aggregate = []
for variant, records in groups.items():
    assert len(records) == 100 and {r["id"] for r in records} == ids
    subsets = defaultdict(list)
    for r in records:
        for group in (
            "all",
            r["task"],
            ("4k–8k", "8k–12k", "12k–16k")[min((r["length"] - 4096) // 4096, 2)],
        ):
            subsets[group].append(r)
    for name, rs in subsets.items():
        denominator = sum(baseline[r["id"]] for r in rs)
        perf = (
            100 * sum(r["score"] for r in rs) / denominator
            if denominator
            else float("nan")
        )
        ratio = sum(r["raw"] for r in rs) / sum(r["bytes"] for r in rs)
        output = aggregate if name == "all" else lines
        output.append(
            f"| {name} | {variant} | {len(rs)} | {ratio:.2f}× | {perf:.2f} | "
            f"{max(r['seconds'] for r in rs):.2f} | {sum(r['seconds'] > 60 for r in rs)} | "
            f"{max(r['peak'] for r in rs) / 2**30:.2f} |"
        )
header_end = next(i for i, line in enumerate(lines) if line.startswith("|---")) + 1
lines[header_end:header_end] = aggregate
(ROOT / "bench/results.md").write_text("\n".join(lines) + "\n")
print("\n".join(line for line in lines if line.startswith("| all")))
