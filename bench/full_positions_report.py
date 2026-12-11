"""Report the four full-position LongBench runs and their matched eviction controls."""
import argparse
import json
import os
from pathlib import Path
from statistics import mean

import numpy as np


def load_rows(folder, condition, ids):
    rows = [
        row for i in range(16)
        for row in json.loads((folder / condition / f"{i}.json").read_text())
    ]
    by_id = {r["id"]: r for r in rows}
    assert len(rows) == len(by_id) == len(ids) and set(ids) == set(by_id)
    return [by_id[key] for key in ids]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("job")
    parser.add_argument("--prior", default="1006136")
    parser.add_argument("--prior-delayed", default="1006156")
    args = parser.parse_args()
    bench = Path(__file__).resolve().parent
    folder = Path(os.environ["KV_WORK"]) / "prompt-audit"
    ids = [r["id"] for r in json.loads((bench / "samples.json").read_text())]
    arms = {
        "full_kitty": "全位置 Kitty",
        "full_mixkvq": "全位置 MixKVQ",
        "kitty": "5% Kitty",
        "mix5": "5% MixKVQ",
    }
    lines = [
        "# 全位置 Kitty 與 MixKVQ",
        "",
        f"Slurm Job `{args.job}`。四組沿用相同 LongBench 100 題、各任務指標和生成上限。"
        "完整 bf16 參考、兩個全位置組與 5% MixKVQ 對照均重新計算。5% Kitty 對照取自上一輪。",
        "",
        "採用專案已凍結的量化設定。每頁 64 個位置，每個 K head 的 128 個通道中，"
        "Kitty 使用 16 個 INT4 與 112 個 INT2；MixKVQ 使用 6 個 bf16、38 個 INT4 與 84 個 INT2。"
        "兩者的 V 都用 INT2，最後 8 個位置的 K/V 都保留 bf16。全位置組按原順序編碼所有位置，"
        "每四層分塊以 DEFLATE level 1 無損封裝。每題皆檢查還原的 36 層 K/V 尺寸。",
        "",
        "Performance 為相對該條件完整 bf16 的得分百分比。壓縮率用原始 KV 總 bytes 除以 "
        "torch.save 封裝物件總 bytes。耗時為 H200 上有同步的 compress 與 decompress 時間總和，"
        "列為各條件 100 題的平均及最大值。",
        "",
        "| 條件 | 版本 | 參考總分 | 版本總分 | Performance | 壓縮率 | 平均 / 最大 codec 秒 |",
        "|---|---|---:|---:|---:|---:|---:|",
    ]
    retrieval = []
    paired = []
    samples = json.loads((bench / "samples.json").read_text())
    groups = {}
    for idx, sample in enumerate(samples):
        groups.setdefault(sample["task"], []).append(idx)
    rng = np.random.default_rng(42)
    draws = np.concatenate(
        [rng.choice(indices, (10000, len(indices))) for indices in groups.values()], axis=1
    )
    for condition in ["original", "original_delayed", "compact", "delayed"]:
        prior = args.prior_delayed if condition == "original_delayed" else args.prior
        rows = load_rows(folder / args.job, condition, ids)
        previous = load_rows(folder / prior, condition, ids)
        for row, old in zip(rows, previous, strict=True):
            for key in ("id", "raw", "cut", "length", "task", "reference", "ref_score"):
                assert row[key] == old[key], (condition, row["id"], key)
            row["kitty"] = old["kitty"]
        denom = sum(row["ref_score"] for row in rows)
        for arm, label in arms.items():
            pts = sum(row[arm]["score"] for row in rows)
            ratio = sum(row["raw"] for row in rows) / sum(row[arm]["bytes"] for row in rows)
            times = [row[arm]["codec_s"] for row in rows if "codec_s" in row[arm]]
            elapsed = f"{mean(times):.2f} / {max(times):.2f}" if times else "—"
            lines.append(f"| {condition} | {label} | {denom:.2f} | {pts:.2f} | "
                         f"{100 * pts / denom:.2f}% | {ratio:.2f}× | {elapsed} |")
        ref = np.array([r["ref_score"] for r in rows])
        for full, other in [("full_kitty", "kitty"), ("full_mixkvq", "mix5"),
                            ("full_mixkvq", "full_kitty")]:
            diff = np.array([r[full]["score"] - r[other]["score"] for r in rows])
            lo, hi = np.percentile(100 * diff[draws].sum(1) / ref[draws].sum(1), [2.5, 97.5])
            paired.append(f"| {condition} | {arms[full]} − {arms[other]} | "
                          f"{100 * diff.sum() / denom:+.2f} | [{lo:+.2f}, {hi:+.2f}] |")
        subset = [r for r in rows if r["task"].startswith("passage_retrieval_")]
        assert len(subset) == 10
        scores = [sum(r["ref_score"] for r in subset)]
        scores.extend(sum(r[a]["score"] for r in subset) for a in arms)
        retrieval.append(f"| {condition} | " + " | ".join(f"{s:.2f}" for s in scores) + " |")
    lines += ["", "中英文段落檢索合計 10 題的原始總分，滿分為 10。", "",
              "| 條件 | 完整 bf16 | " + " | ".join(arms.values()) + " |",
              "|---|---:|---:|---:|---:|---:|", *retrieval, "",
              f"各題輸出與得分位於 `{folder / args.job}`。"]
    lines += ["", "同題配對的 Performance 差值（百分點）。區間以任務分層 bootstrap 10,000 次估計。", "",
              "| 條件 | 比較 | 差值 | 95% 區間 |", "|---|---|---:|---:|", *paired]
    (bench / "full-positions-results.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
