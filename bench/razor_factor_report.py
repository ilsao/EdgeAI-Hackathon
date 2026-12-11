"""Report only matched original-template LongBench-v1 rows."""
import argparse
import json
import os
from pathlib import Path

import numpy as np

from full_positions_report import load_rows

ARMS = ("razor_puzzle_int4", "razor_puzzle_mix", "compress90_razor_mix", "compress90_razor_puzzle_mix")
LABELS = {
    "identity": "完整 bf16",
    "razor_puzzlekv": "RazorAttn + PuzzleKV",
    "razor_mixkvq": "RazorAttn + MixKVQ",
    ARMS[0]: "A · RazorAttn + PuzzleKV + INT4",
    ARMS[1]: "B · RazorAttn + PuzzleKV + MixKVQ",
    ARMS[2]: "C · CompressKV 90% + RazorAttn + MixKVQ",
    ARMS[3]: "D · CompressKV 90% + RazorAttn + PuzzleKV + MixKVQ",
}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("job")
    args = parser.parse_args()
    bench = Path(__file__).resolve().parent
    work = Path(os.environ["KV_WORK"])
    ids = [s["id"] for s in json.loads((bench/"samples.json").read_text())]
    condition = "original_delayed"
    output = work/"razor_factor"/args.job
    rows = load_rows(output, condition, ids)
    assert len(rows) == 100 and all(r["producer_job"] == args.job for r in rows)
    for arm, folder in (("identity", "prompt-audit/1006156"),
                        ("razor_mixkvq", "razor_mixkvq/1012051"),
                        ("razor_puzzlekv", "razor_puzzlekv/1012086")):
        for r, old in zip(rows, load_rows(work/folder, condition, ids), strict=True):
            assert all(r[key] == old[key] for key in ("id", "task", "length", "cut", "raw", "ref_score"))
            r[arm] = old[arm]
    reference = np.array([r["ref_score"] for r in rows])
    raw = sum(r["raw"] for r in rows)
    metrics = {}
    lines = ["# 四組 RazorAttention 壓縮實驗", "",
             "原版 LongBench-v1 同一批 100 題。文章 prefill 後壓縮並寫入磁碟，"
             "另啟程序還原後才接上原版後綴。Qwen3-8B 關閉 thinking 並使用 greedy decoding。",
             "", "| 配置 | 得分總和 | Performance | 壓縮率 | 段落檢索 /10 |",
             "|---|---:|---:|---:|---:|"]
    for arm, label in LABELS.items():
        total = sum(r[arm]["score"] for r in rows)
        perf = 100*total/reference.sum()
        ratio = raw/sum(r[arm]["bytes"] for r in rows)
        retrieval = sum(r[arm]["score"] for r in rows if r["task"].startswith("passage_retrieval"))
        metrics[arm] = (perf, ratio)
        lines.append(f"| {label} | {total:.2f} | {perf:.2f}% | {ratio:.2f}× | {retrieval:.2f} |")
    lines.extend(["", "Performance 以完整 bf16 的得分總和為分母。壓縮率為原始 KV 總位元組除以 torch.save 回傳物件的總位元組。", "",
                  "| H200 配置 | 壓縮＋還原平均秒 | 全流程平均秒 | 全流程最大秒 | 超過 60 秒 | 峰值 GiB |",
                  "|---|---:|---:|---:|---:|---:|"])
    for arm in ARMS:
        records = [r[arm] for r in rows]
        times = np.array([v["total_s"] for v in records])
        lines.append(f"| {LABELS[arm]} | {np.mean([v['codec_s'] for v in records]):.2f} | {times.mean():.2f} | "
                     f"{times.max():.2f} | {(times>60).sum()}/100 | {max(v['peak'] for v in records)/2**30:.2f} |")
    lines.extend(["", "配對比較使用依任務分層的 10,000 次 bootstrap。Performance 差值以百分點表示。", "",
                  "| 比較 | Performance 差值 | 95% 區間 | 壓縮率差值 |", "|---|---:|---:|---:|"])
    tasks = {}
    for i, r in enumerate(rows):
        tasks.setdefault(r["task"], []).append(i)
    rng = np.random.default_rng(42)
    draw = np.concatenate([rng.choice(v, (10000,len(v))) for v in tasks.values()], axis=1)
    a,b,c,d = ARMS
    for arm, control in ((a,"razor_puzzlekv"),(b,a),(c,"razor_mixkvq"),(d,b),(d,c)):
        delta = np.array([r[arm]["score"] - r[control]["score"] for r in rows])
        low,high = np.percentile(100*delta[draw].sum(1)/reference[draw].sum(1), [2.5,97.5])
        lines.append(f"| {LABELS[arm]} 對 {LABELS[control]} | {100*delta.sum()/reference.sum():+.2f} | "
                     f"[{low:+.2f}, {high:+.2f}] | {metrics[arm][1]-metrics[control][1]:+.2f}× |")
    lines.extend(["", "## 配置與產物", "",
                  "- 四組共用 77/288 個 retrieval heads 與 Razor 中段均值補償。"
                  "全都使用 DEFLATE level 1 無損封裝。",
                  "- A、B、D 用 32-token 頁及 K/V rank 16/14。首尾頁維持 bf16，左因子沿每個 rank 分量量化為 INT4。"
                  "A 的右因子使用 INT4。B、D 的 K 右因子以原 GQA queries 和原始頁面 K 通道範圍排序，"
                  "對 6/38/84 個通道分別使用 bf16/INT4/INT2，V 右因子按 64 通道一組使用 INT2。",
                  "- C、D 的 90% 指 Razor 之前的跨層平均保留率。凍結 D 校準後按 head 選位，"
                  "使用最近 32 個前綴 queries，保留末 8 個 token，滿額層的剩餘預算分配給其餘層。"
                  "C 直接對 Razor 後的稠密 KV 做既有 MixKVQ；各層後綴 RoPE 位置仍沿用原文。", "",
                  f"評測作業 `{args.job}`。逐題資料位於 `{output/condition}`。"
                  f"日誌位於 `{bench.parent}/logs/slurm/slurm-{args.job}_<0–15>.out`。", ""])
    for arm in ARMS:
        lines.append(f"- {LABELS[arm]} 的提交檔為 `diagnostic_submissions/{arm}/compress.py` 與同目錄的 `assets.pt`。")
    report = "\n".join(lines)+"\n"
    (bench/"razor-factor-results.md").write_text(report)
    print(report)


if __name__ == "__main__":
    main()
