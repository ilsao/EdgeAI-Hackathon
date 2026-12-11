"""Paired original-template results for RazorAttention hybrids on LongBench-v1."""
import argparse
import json
import os
from pathlib import Path

import numpy as np

from full_positions_report import load_rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mix_job")
    parser.add_argument("puzzle_job", nargs="?")
    args = parser.parse_args()
    bench = Path(__file__).resolve().parent
    work = Path(os.environ["KV_WORK"])
    ids = [r["id"] for r in json.loads((bench / "samples.json").read_text())]
    condition = "original_delayed"
    mix = "razor_mixkvq"
    puzzle = "razor_puzzlekv"
    runs = {mix: args.mix_job}
    if args.puzzle_job:
        runs[puzzle] = args.puzzle_job
    current = load_rows(work / "prompt-audit/1006156", condition, ids)
    controls = [("papers/1011946", ("razor", "razor_kitty", "puzzlekv")),
                ("prompt-audit/1006220", ("full_mixkvq", "full_kitty"))]
    for folder, arms in controls + [(f"{arm}/{job}", (arm,)) for arm, job in runs.items()]:
        for r, other in zip(current, load_rows(work / folder, condition, ids), strict=True):
            assert all(r[k] == other[k] for k in ("id", "task", "length", "cut", "raw", "ref_score"))
            if "reference" in other:
                assert r["identity"]["prediction"] == other["reference"]
            for arm in arms:
                if arm in runs:
                    assert other["producer_job"] == runs[arm]
                r[arm] = other[arm]

    labels = {
        "identity": "完整 bf16", "full_kitty": "全位置 Kitty", "full_mixkvq": "全位置 MixKVQ",
        "puzzlekv": "全位置 PuzzleKV", "razor": "RazorAttention", "razor_kitty": "RazorAttention + Kitty",
        mix: "RazorAttention + MixKVQ",
    }
    if args.puzzle_job:
        labels[puzzle] = "RazorAttention + PuzzleKV"
    ref = np.array([r["ref_score"] for r in current])
    lines = ["# RazorAttention 組合實驗", "",
             "同一批 LongBench-v1 100 題，使用原版模板。在文章結尾切開前綴，壓縮、序列化、另啟程序還原後才輸入後綴。"
             "77/288 個 retrieval heads 保留全文，其餘保留前 4 個與最近 max(4000, ⌊S/5⌋) 個位置。"
             "省略的中段以平均 K/V 補償，還原時按原長度複製。", "",
             "- MixKVQ 使用文章前綴最後 32 個 queries，按原始 GQA head 分組計分。"
             "每頁 64 個位置，K 有 6 個 bf16、38 個 INT4、84 個 INT2 通道，V 為 INT2，最後 8 個位置保留 bf16。"]
    if args.puzzle_job:
        lines += ["- PuzzleKV 將保留序列分成 32-token 頁。第一頁、最後一個完整頁及尾端不足一頁的部分保留 bf16。"
                  "其餘頁對 post-RoPE K 和 V 做低秩分解，rank 分別為 16 和 14。中段補償向量位於第一頁。"]
    lines += ["", "生成時固定使用 greedy decoding 並關閉 thinking。壓縮資料最後以 DEFLATE level 1 無損封裝。"
              "壓縮率以 bf16 總位元組除以 torch.save 後的總位元組計算。Performance 以相同題目的完整 bf16 總分為分母。",
              "", "| 配置 | 得分總和 | Performance | 壓縮率 | 段落檢索 /10 |", "|---|---:|---:|---:|---:|"]
    for arm, label in labels.items():
        pts = sum(r[arm]["score"] for r in current)
        ratio = sum(r["raw"] for r in current) / sum(r[arm]["bytes"] for r in current)
        retrieval = sum(r[arm]["score"] for r in current if r["task"].startswith("passage_retrieval_"))
        lines.append(f"| {label} | {pts:.2f} | {100*pts/ref.sum():.2f}% | {ratio:.2f}× | {retrieval:.2f} |")

    groups = {}
    for i, r in enumerate(current):
        groups.setdefault(r["task"], []).append(i)
    rng = np.random.default_rng(42)
    draws = np.concatenate([rng.choice(g, (10000, len(g))) for g in groups.values()], axis=1)
    comparisons = [(mix, arm) for arm in ("razor", "razor_kitty", "full_mixkvq", "full_kitty")]
    if args.puzzle_job:
        comparisons.extend([(puzzle, "razor"), (puzzle, "puzzlekv"), (mix, puzzle)])
    lines += ["", "同題 Performance 差值以百分點表示，95% 區間依任務分層 bootstrap 10,000 次。",
              "", "| 比較 | 差值 | 95% 區間 |", "|---|---:|---:|"]
    for new, control in comparisons:
        delta = np.array([r[new]["score"] - r[control]["score"] for r in current])
        lo, hi = np.percentile(100*delta[draws].sum(1)/ref[draws].sum(1), [2.5, 97.5])
        lines.append(f"| {labels[new]} − {labels[control]} | {100*delta.sum()/ref.sum():+.2f} | [{lo:+.2f}, {hi:+.2f}] |")

    lines += ["", "| H200 作業 | codec 平均秒 | 全流程平均秒 | 全流程最大秒 | 超過 60 秒 | 峰值 GiB |",
              "|---|---:|---:|---:|---:|---:|"]
    for arm, job in runs.items():
        records = [r[arm] for r in current]
        seconds = np.array([x["total_s"] for x in records])
        lines.append(f"| {labels[arm]} ({job}) | {np.mean([x['codec_s'] for x in records]):.2f} | "
                     f"{seconds.mean():.2f} | {seconds.max():.2f} | {(seconds > 60).sum()}/100 | "
                     f"{max(x['peak'] for x in records)/2**30:.2f} |")
    lines += [""]
    for arm, job in runs.items():
        lines.append(f"- {labels[arm]} 逐題資料位於 `{work/arm/job/condition}`，日誌位於 `{bench.parent}/logs/slurm/slurm-{job}_<0–15>.out`。")
    name = "razor-mix-puzzle-results.md" if args.puzzle_job else "razor-mix-results.md"
    (bench/name).write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
