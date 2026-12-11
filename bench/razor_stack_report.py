"""Audit conditional compression gains and compare new codecs with the D control."""
import argparse
import json
import os
from pathlib import Path

import numpy as np

from full_positions_report import load_rows

DENSE = "razor_mixkvq"
FACTOR = "razor_puzzle_mix"
SELECT = "compress90_razor_mix"
CONTROL = "compress90_razor_puzzle_mix"
REFIT = "razor_refit"
COMPLEMENT = "razor_complement"
GUARDED = "razor_guarded"
COMBINED = "razor_complement_guarded"
LABELS = {
    DENSE: "Razor + MixKVQ",
    FACTOR: "B · Razor + PuzzleKV + MixKVQ",
    SELECT: "C · 90% 選位 + Razor + MixKVQ",
    CONTROL: "D · 90% 選位 + Razor + PuzzleKV + MixKVQ",
    REFIT: "固定量化左因子後重新擬合右因子",
    COMPLEMENT: "與 Razor 分工的選位",
    GUARDED: "逐頁選擇最終重建誤差較低的因子",
    COMBINED: "分工選位 + 逐頁選擇因子",
}


def position_audit(rows):
    from d2o_check import load
    old = load(CONTROL).KVCompressor(None, None)
    new = load(COMPLEMENT).KVCompressor(None, None)
    raw = only_razor = after_selector = original_stack = new_stack = 0

    def slots(n, retrieval):
        return n if retrieval else min(n, 5 + max(4000, n//5))

    for row in rows:
        n = row["cut"]
        budgets = old.budgets(n, 36)
        counts = new.retrieval_lengths(n, 36)
        for i, heads in enumerate(old.retrieval):
            for h, retrieval in enumerate(heads):
                raw += n
                only_razor += slots(n, retrieval)
                after_selector += budgets[i]
                original_stack += slots(budgets[i], retrieval)
                new_stack += slots(counts[i][h], retrieval)
    return raw, only_razor, raw-after_selector, original_stack, new_stack


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("job")
    parser.add_argument("--audit-job", default="1012313")
    args = parser.parse_args()
    bench = Path(__file__).resolve().parent
    work = Path(os.environ["KV_WORK"])
    ids = [s["id"] for s in json.loads((bench / "samples.json").read_text())]
    rows = load_rows(work / "razor_stack" / args.job, "original_delayed", ids)
    assert len(rows) == 100 and all(r["producer_job"] == args.job for r in rows)
    for folder, arms in (("razor_mixkvq/1012051", (DENSE,)),
                         ("razor_factor/1012196", (FACTOR, SELECT, CONTROL))):
        old = load_rows(work / folder, "original_delayed", ids)
        for new, prior in zip(rows, old, strict=True):
            assert all(new[k] == prior[k] for k in ("id", "task", "cut", "length", "raw", "ref_score"))
            for arm in arms:
                new[arm] = prior[arm]

    tasks = {}
    for i, r in enumerate(rows):
        tasks.setdefault(r["task"], []).append(i)
    rng = np.random.default_rng(42)
    draws = np.concatenate([rng.choice(g, (10000, len(g))) for g in tasks.values()], axis=1)
    reference = np.array([r["ref_score"] for r in rows])
    ref_draws = reference[draws].sum(1)

    def performance(points):
        return 100 * points.sum() / reference.sum()

    def interval(points):
        lo, hi = np.percentile(100 * points[draws].sum(1) / ref_draws, [2.5, 97.5])
        return f"[{lo:.2f}, {hi:.2f}]"

    audit_log = bench.parent / "logs" / "slurm" / f"slurm-{args.audit_job}_4294967294.out"
    diagnostics = []
    for line in audit_log.read_text().splitlines():
        fields = line.split()
        if len(fields) != 12 or fields[0] not in ("K", "V") or fields[1] != "pages":
            continue
        if fields[3] != "before_right_quant_nmse" or fields[6] != "final_nmse_D_refit_guard" or fields[10] != "refit_worse_pages":
            raise ValueError(f"Unexpected page diagnostic in {audit_log}")
        before, after, old, refit, guard = (100*float(fields[i]) for i in (4,5,7,8,9))
        diagnostics.append(f"| {fields[0]} | {int(fields[2]):,} | {before:.4f}% | {after:.4f}% | "
                           f"{old:.4f}% | {refit:.4f}% | {guard:.4f}% | {int(fields[11]):,} |")
    if len(diagnostics) != 2:
        raise ValueError(f"No complete K/V audit in {audit_log}")

    raw = sum(r["raw"] for r in rows)
    scores = {a: np.array([r[a]["score"] for r in rows]) for a in LABELS}
    wire = {a: sum(r[a]["bytes"] for r in rows) for a in LABELS}
    ratio = {a: raw / wire[a] for a in LABELS}
    lines = ["# KV 壓縮的條件效益與四組新方法", "",
             "所有配置共用同一批原版 LongBench-v1 100 題、完整 bf16 參考、關閉 thinking 的 greedy decoding。"
             "先壓縮並序列化文章前綴，換程序還原後才輸入原版後綴。"
             f"原始 bf16 KV 共 {raw:,} 位元組，未壓縮答案得分總和為 {reference.sum():.4f}。", "",
             "| 配置 | 得分總和 | Performance | 95% 區間 | 序列化總位元組 | 壓縮率 | 段落檢索 /10 |",
             "|---|---:|---:|---:|---:|---:|---:|"]
    retrieval = [i for i, r in enumerate(rows) if r["task"].startswith("passage_retrieval_")]
    assert len(retrieval) == 10
    for arm, label in LABELS.items():
        points = scores[arm]
        lines.append(f"| {label} | {points.sum():.4f} | {performance(points):.2f}% | {interval(points)} | "
                     f"{wire[arm]:,} | {ratio[arm]:.2f}× | {points[retrieval].sum():.2f} |")
    lines += ["", "## 配對比較", "",
              "依任務分層，以題目為單位做 10,000 次 bootstrap。每次重抽後重新計算相同題目的 bf16 分母。"
              "Performance 差值採百分點。區間描述這批題目的抽樣變異，未包含題庫或硬體差異。", "",
              "| 方法與對照 | Performance 差值 | 差值 95% 區間 | 較對照多省的位元組比例 |",
              "|---|---:|---:|---:|"]
    for arm, base in ((FACTOR, DENSE), (CONTROL, SELECT), (SELECT, DENSE), (CONTROL, FACTOR),
                      (REFIT, CONTROL), (COMPLEMENT, CONTROL), (GUARDED, CONTROL), (COMBINED, CONTROL),
                      (COMBINED, COMPLEMENT), (COMBINED, GUARDED)):
        delta = scores[arm] - scores[base]
        saved = 100 * (1-wire[arm]/wire[base])
        lines.append(f"| {LABELS[arm]} 對 {LABELS[base]} | {performance(delta):+.2f} | "
                     f"{interval(delta)} | {saved:+.2f}% |")
    joint = scores[COMBINED] - scores[COMPLEMENT] - scores[GUARDED] + scores[CONTROL]
    predicted_joint = ratio[COMPLEMENT] * ratio[GUARDED] / ratio[CONTROL]
    lines += ["", f"以 D 為起點，同時啟用分工選位與逐頁因子選擇所產生的 Performance 交互作用為 "
              f"{performance(joint):+.2f} 個百分點，95% 區間 {interval(joint)}。"
              f"壓縮效益按比例相乘時預期 {predicted_joint:.3f}×，聯合實測 {ratio[COMBINED]:.3f}×。"]
    positions, razor_slots, dropped, d_slots, disjoint_slots = position_audit(rows)
    interaction = scores[CONTROL] - scores[FACTOR] - scores[SELECT] + scores[DENSE]
    predicted = ratio[FACTOR] * ratio[SELECT] / ratio[DENSE]
    lines += ["", "## 歷史 2×2 實驗的交互作用", "",
              "以 Razor + MixKVQ 為共同起點，B 切換成低秩因子編碼，C 加入 90% 選位，D 同時套用兩項。"
              f"若相對節省的位元組比例互相獨立，D 的預期壓縮率為 R_B × R_C / R_起點 = {predicted:.3f}×。"
              f"實測為 {ratio[CONTROL]:.3f}×，其序列化大小比該預期高 {100*(predicted/ratio[CONTROL]-1):.3f}%。",
              "", f"以 P_D − P_B − P_C + P_起點 計算回答分數的交互作用，"
              f"估計為 {performance(interaction):+.2f} 個百分點，95% 區間 {interval(interaction)}。"
              "位元組比率衡量儲存成本，分數量到生成答案的改變，兩者均無法單獨證明誤差向量正交。", "",
              "## 選位重疊與重建誤差", "",
              "逐題檢查這 100 個文章前綴並按層和 KV head 計數。每個位置計一個 K/V 對，"
              f"含 Razor 中段的單一補償位置。原始共 {positions:,} 個位置，單用 Razor 後有 {razor_slots:,} 個。"
              f"D 在 Razor 之前移除了 {dropped:,} 個位置，Razor 後有 {d_slots:,} 個，"
              f"相對單用 Razor 再減少 {razor_slots-d_slots:,} 個，增量占第一次移除數的 {100*(razor_slots-d_slots)/dropped:.2f}%。"
              f"分工選位後有 {disjoint_slots:,} 個位置。計數衡量送入頁面編碼的有效位置。"
              "欄表中的序列化位元組另含因子、量化參數及打包開銷。", "",
              "普通 head 的有效長度是 min(s, 5 + max(4000, ⌊s/5⌋))，其中 5 為前四個位置與一個補償向量。"
              "當最近 4000 個位置的下限生效且中段足夠長，繼續縮短輸入不會改變有效長度。"
              "新方法將總刪除預算集中在 77/288 個 retrieval heads，保護每個 head 的前 4 與後 8 個位置。"
              "對單一 query，若刪除的注意力機率質量為 p，原輸出與保留後輸出之差等於 p 乘以被刪與被保留兩組的加權 V 均值之差。"
              "這解釋了位元組節省與問答得分可以分別變動。", "",
              "對單頁 X，令 A 為解碼器實際還原的 INT4 左因子，B★ = A†X。最小平方的正規方程給出 Aᵀ(X−AB★)=0，"
              "因此對任何可解碼的右因子 C，有 ‖X−AC‖²_F = ‖X−AB★‖²_F + ‖A(B★−C)‖²_F。"
              "舊版使用未量化基底 U 的 UᵀX。逐頁選擇版本對舊版與重估版各自完成右因子量化及 bf16 還原，"
              "直接儲存平方誤差較小的候選，舊候選於平手時優先。此保證限於該頁的重建度量。", "",
              "對 manifest 前三篇文章取樣，每五個 head 打包群組的第一個真實 head，統計其所有內頁。"
              "表中為各頁平方誤差加總後除以原始頁面能量的比例。",
              "", "| KV | 頁數 | 右因子量化前 D | 右因子量化前重擬合 | 最終 D | 最終重擬合 | 最終逐頁選擇 | 重擬合後變差頁數 |",
              "|---|---:|---:|---:|---:|---:|---:|---:|", *diagnostics, "",
              f"真實頁面的重建誤差診斷見[Slurm 記錄]({audit_log})。", "",
              "## H200 耗時", "",
              "| 配置 | codec 平均秒 | 單題平均秒 | 單題最長秒 | >60 秒 | 峰值 GiB |",
              "|---|---:|---:|---:|---:|---:|"]
    for arm in (CONTROL, REFIT, COMPLEMENT, GUARDED, COMBINED):
        rec = [r[arm] for r in rows]
        times = np.array([v["total_s"] for v in rec])
        lines.append(f"| {LABELS[arm]} | {np.mean([v['codec_s'] for v in rec]):.2f} | "
                     f"{times.mean():.2f} | {times.max():.2f} | {int((times>60).sum())}/100 | "
                     f"{max(v['peak'] for v in rec)/2**30:.2f} |")
    candidates = [a for a in LABELS if performance(scores[a]) >= 95]
    winner = max(candidates, key=lambda a: (round(ratio[a], 2), performance(scores[a])))
    lines += ["", f"依本地 Performance ≥95 與壓縮率取兩位小數的排序，首選為 **{LABELS[winner]}**，"
              f"{ratio[winner]:.2f}×、{performance(scores[winner]):.2f}%，"
              f"其絕對 Performance 的分層 bootstrap 95% 區間為 {interval(scores[winner])}。", "",
              f"新版本評測作業 `{args.job}`，逐題分片位於 `{work/'razor_stack'/args.job/'original_delayed'}`。"
              f"日誌位於 `{bench.parent}/logs/slurm/slurm-{args.job}_<0–15>.out`。"
              "歷史對照沿用 Slurm 作業 1012051 與 1012196。"]
    report = "\n".join(lines) + "\n"
    (bench / "razor-stack-results.md").write_text(report)
    print(report)


if __name__ == "__main__":
    main()
