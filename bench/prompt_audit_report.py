"""Summarize the paired prompt experiment after all 16 Slurm shards finish."""
import json
import os
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

root = Path(__file__).resolve().parents[1]
job, extra_job = sys.argv[1:]
folder = Path(os.environ["KV_WORK"]) / "prompt-audit"
sample = json.loads((root / "bench/samples.json").read_text())
ids = [r["id"] for r in sample]
groups = defaultdict(list)
for i, r in enumerate(sample):
    groups[r["task"]].append(i)
rng = np.random.default_rng(42)
draws = np.concatenate([rng.choice(idx, (10000, len(idx))) for idx in groups.values()], axis=1)
arms = ["identity", "bf5", "kitty"]
conditions = ["original", "original_delayed", "compact", "delayed"]
lines = [
    "# LongBench prompt 與 5% KV 選位對照",
    "",
    f"Slurm jobs `{job}`、`{extra_job}`。沿用原先抽出的 100 題、D 校準、每題解碼上限與 LongBench 任務指標。"
    "每個條件各自建立完整 KV 參考，Performance 為該版本總分除以該條件的完整 KV 總分 × 100。",
    "",
    "- original 保留 LongBench 模板，壓縮時看得到完整輸入。",
    "- original_delayed 使用相同原版序列，在原文結尾壓縮。LongBench 原版置於原文之前的任務說明仍然可見。",
    "- compact 保留原文、範例與問題，將指示改寫並置於原文後，壓縮時看得到完整輸入。",
    "- delayed 與 compact 的最終 token 序列逐題相同，在原文結尾壓縮。任務指示及個別問題在還原後輸入。對摘要及計數等題型，延後的是任務指示。",
    "",
    "每個條件分兩個程序執行。第一個程序產生未序列化的參考輸出並儲存三個版本的 payload；第二個重新載入模型與 compressor 後還原並生成。"
    "可見問題條件會從 cache 移去最後一個 prompt token 並重算，所有版本獨立生成首個答案 token。"
    "壓縮率以該條件實際進入壓縮器的原始 KV 總 bytes 除以序列化後的總 bytes 計算。",
    "",
    "| 條件 | 版本 | 參考總分 | 版本總分 | Performance | 壓縮率 | 和參考輸出完全相同 |",
    "|---|---|---:|---:|---:|---:|---:|",
]
boot = {}
metrics = {}
ordered = {}
for condition in conditions:
    rows = [r for i in range(16) for r in json.loads((folder/(extra_job if condition == "original_delayed" else job)/condition/f"{i}.json").read_text())]
    lookup = {r["id"]: r for r in rows}
    assert len(rows) == len(lookup) == len(ids) and set(lookup) == set(ids)
    rows = ordered[condition] = [lookup[k] for k in ids]
    ref = np.array([r["ref_score"] for r in rows])
    for arm in arms:
        val = np.array([r[arm]["score"] for r in rows])
        perf = 100 * val.sum() / ref.sum()
        metrics[condition, arm] = perf
        boot[condition, arm] = 100 * val[draws].sum(1) / ref[draws].sum(1)
        ratio = sum(r["raw"] for r in rows) / sum(r[arm]["bytes"] for r in rows)
        exact = sum(r[arm]["prediction"] == r["reference"] for r in rows)
        lines.append(f"| {condition} | {arm} | {ref.sum():.2f} | {val.sum():.2f} | {perf:.2f}% | {ratio:.2f}× | {exact}/100 |")

for a, b in [("original", "original_delayed"), ("compact", "delayed")]:
    assert all(x["length"] == y["length"] for x, y in zip(ordered[a], ordered[b], strict=True))
lines += ["", "差值以 Performance 百分點表示。括號為按任務分層、逐題配對重抽 10,000 次的 95% 百分位區間，只描述這組 LongBench 樣本。", ""]
for a, b in [("original", "compact"), ("original", "original_delayed"), ("compact", "delayed"), ("original_delayed", "delayed")]:
    for arm in ["bf5", "kitty"]:
        low, high = np.percentile(boot[b, arm] - boot[a, arm], [2.5, 97.5])
        lines.append(f"- {arm} 從 {a} 改為 {b}：{metrics[b,arm]-metrics[a,arm]:+.2f} [{low:+.2f}, {high:+.2f}]。")
lines += ["", "| 條件 | 完整輸入長度範圍 | 壓縮前綴長度範圍 | 壓縮前綴落在 4096–16384 的題數 |", "|---|---:|---:|---:|"]
for c, rows in ordered.items():
    lens = [r["length"] for r in rows]
    cuts = [r["cut"] for r in rows]
    lines.append(f"| {c} | {min(lens)}–{max(lens)} | {min(cuts)}–{max(cuts)} | {sum(4096<=s<=16384 for s in cuts)}/100 |")
eligible = [i for i in range(len(ids))
            if all(4096 <= ordered[c][i]["cut"] <= 16384 for c in conditions)]
lines += ["", f"四種條件的壓縮前綴均在 4096–16384 tokens 的共同子集有 {len(eligible)} 題。",
          "", "| 條件 | 共同子集 bf5 Performance | 共同子集 Kitty Performance |",
          "|---|---:|---:|"]
for c in conditions:
    rows = [ordered[c][i] for i in eligible]
    denom = sum(r["ref_score"] for r in rows)
    perf = [100 * sum(r[a]["score"] for r in rows) / denom for a in ("bf5", "kitty")]
    lines.append(f"| {c} | {perf[0]:.2f}% | {perf[1]:.2f}% |")
lines += ["", "相同選位時，Kitty 減去 5% bf16 的 Performance 差值（百分點）。", ""]
for c in conditions:
    low, high = np.percentile(boot[c, "kitty"] - boot[c, "bf5"], [2.5, 97.5])
    delta = metrics[c, "kitty"] - metrics[c, "bf5"]
    lines.append(f"- {c}：{delta:+.2f} [{low:+.2f}, {high:+.2f}]。")
lines += ["", "下表顯示同一份精簡模板延後給問題的逐任務變化，分數為各題未正規化的得分總和。",
          "", "| 任務 | 題數 | 完整 KV 可見 | 完整 KV 延後 | bf5 可見 | bf5 延後 | Kitty 可見 | Kitty 延後 |",
          "|---|---:|---:|---:|---:|---:|---:|---:|"]
for task, idx in sorted(groups.items()):
    values = []
    for arm in arms:
        for c in ["compact", "delayed"]:
            total = sum(ordered[c][i][arm]["score"] for i in idx)
            values.append(f"{total:.2f}")
    lines.append(f"| {task} | {len(idx)} | " + " | ".join(values) + " |")
lines += ["", "原始逐題輸出、得分及序列化大小儲存在 " + str(folder) + "。"]
(root/"bench/prompt-audit-results.md").write_text("\n".join(lines) + "\n")
print("\n".join(lines))
