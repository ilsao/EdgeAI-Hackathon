"""Aggregate the five new arms against previously frozen, per-example controls."""
import json
import os
import sys
from pathlib import Path

import numpy as np

BENCH = Path(__file__).resolve().parent
WORK = Path(os.environ["KV_WORK"])
ARMS = ("kvtc_1","kvtc_2","kvtc_4","kvtc_kitty","kvtc_mix")
CONTROLS = ("identity","full_kitty","full_mixkvq")
CONDITIONS = ("original_delayed","delayed")


def load(folder):
    rows = [r for i in range(16) for r in json.loads((folder/f"{i}.json").read_text())]
    by_id = {r["id"]:r for r in rows}
    assert len(rows)==len(by_id)==100
    return by_id


def main():
    job = sys.argv[1]
    sample = json.loads((BENCH/"samples.json").read_text())
    ids = [r["id"] for r in sample]
    groups = {}
    for i,r in enumerate(sample):
        groups.setdefault(r["task"],[]).append(i)
    rng = np.random.default_rng(42)
    draws = np.concatenate([rng.choice(i,(10000,len(i))) for i in groups.values()],1)
    lines = ["# KVTC 延後提問實驗", "",
             f"Slurm 評測 job `{job}`。同一批 LongBench-v1 100 題，"
             "分別在原版及精簡模板的文章結尾切開。表內 Performance 為相對該模板完整 bf16 總分的百分比。"
             "峰值為 H200 上 PyTorch 的 max_memory_allocated（包含模型與同時載入的五組固定參數）。",
             "", "完整 bf16、純 Kitty、純 MixKVQ 逐題結果直接重用。"
             "三個 KVTC 預算為每個 K/V 係數含 fp16 scale、offset 的編碼位元上限。"
             "新版本前 4 與後 128 個位置保留 bf16，舊量化對照僅保留最後 8 個位置為 bf16。"
             "所有量化組使用 DEFLATE 無損封裝，含封裝開銷的實際壓縮率按總 bytes 相除。",
             "", "| 模板 | 配置 | 原始總分 | Performance | 壓縮率 | 段落檢索 /10 | codec 平均秒 | 全流程 平均 / 最大秒 | >60 秒 | 峰值 GiB |",
             "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|"]
    perf, pair_lines, aligned = {}, [], {}
    producers = set()
    for cond in CONDITIONS:
        dest = WORK/"kvtc"/job/cond
        source = WORK/"prompt-audit"
        data = load(dest)
        old = load(source/"1006220"/cond)
        identity = load(source/("1006156" if cond=="original_delayed" else "1006136")/cond)
        assert set(ids)==set(data)==set(old)==set(identity)
        rows = [data[i] for i in ids]
        for r in rows:
            producers.add(r.get("producer_job", job))
            past = old[r["id"]]
            base = identity[r["id"]]
            assert all(r[k]==past[k]==base[k] for k in ("ref_score","cut","length","raw","task"))
            assert past["reference"]==base["identity"]["prediction"]
            r["identity"] = base["identity"]
            for a in CONTROLS[1:]:
                r[a] = past[a]
        aligned[cond]=rows
        ref = np.array([r["ref_score"] for r in rows])
        for arm in (*CONTROLS,*ARMS):
            a = [r[arm] for r in rows]
            scores = np.array([v["score"] for v in a])
            p = 100*scores.sum()/ref.sum()
            ratio = sum(r["raw"] for r in rows)/sum(v["bytes"] for v in a)
            perf[cond,arm] = (p,ratio)
            retrieval = sum(v["score"] for r,v in zip(rows,a) if r["task"].startswith("passage_retrieval_"))
            codec = f'{np.mean([v["codec_s"] for v in a]):.2f}' if "codec_s" in a[0] else "—"
            timing = "— | — | —"
            if "total_s" in a[0]:
                times = np.array([v["total_s"] for v in a])
                peak = max(v["peak"] for v in a)/2**30
                timing = f"{times.mean():.2f} / {times.max():.2f} | {(times>60).sum()} | {peak:.2f}"
            lines.append(f"| {cond} | {arm} | {scores.sum():.2f} | {p:.2f}% | {ratio:.2f}× | "
                         f"{retrieval:.2f} | {codec} | {timing} |")
            if arm in ARMS:
                comp = {"kvtc_kitty":"full_kitty","kvtc_mix":"full_mixkvq"}.get(arm,"identity")
                delta = scores-np.array([r[comp]["score"] for r in rows])
                lo,hi=np.percentile(100*delta[draws].sum(1)/ref[draws].sum(1),[2.5,97.5])
                pair_lines.append(f"| {cond} | {arm} − {comp} | {100*delta.sum()/ref.sum():+.2f} | [{lo:+.2f}, {hi:+.2f}] |")
    lines += ["", "同題對照的 Performance 差值，以百分點表示。95% 區間使用任務分層配對 bootstrap 10,000 次。",
              "", "| 模板 | 比較 | 差值 | 95% 區間 |", "|---|---|---:|---:|", *pair_lines]
    eligible = [j for j in range(100) if all(4096<=aligned[c][j]["cut"]<=16384 for c in CONDITIONS)]
    lines += ["", f"兩模板壓縮前綴均在 4096–16384 的共同子集有 {len(eligible)} 題。",
              "", "| 配置 | 原版 Performance | 精簡 Performance |", "|---|---:|---:|"]
    for arm in (*CONTROLS,*ARMS):
        subset = []
        for c in CONDITIONS:
            rows=[aligned[c][i] for i in eligible]
            subset.append(100*sum(r[arm]["score"] for r in rows)/sum(r["ref_score"] for r in rows))
        lines.append(f"| {arm} | {subset[0]:.2f}% | {subset[1]:.2f}% |")
    passing=[a for a in ARMS if all(perf[c,a][0]>=95 for c in CONDITIONS)]
    passing.sort(key=lambda a:(round(perf[CONDITIONS[0],a][1],2),perf[CONDITIONS[0],a][0]),reverse=True)
    lines += ["", "五個新配置依兩模板皆達 95 後，以原版壓縮率排名：" +
              ("、".join(passing) if passing else "無合格配置") + "。", "",
              f"逐題分數、生成文字、大小與計時位於 `{WORK/'kvtc'/job}`。"]
    eligible_controls = [a for a in (*CONTROLS, *ARMS)
                         if all(perf[c,a][0] >= 95 for c in CONDITIONS)]
    best = max(eligible_controls, key=lambda a:(round(perf[CONDITIONS[0],a][1],2),
                                                perf[CONDITIONS[0],a][0]))
    lines += ["", f"含既有對照的本地最高合格壓縮率：{best}，"
              f"{perf[CONDITIONS[0],best][1]:.2f}×。兩項排名只使用本地品質門檻與壓縮率；"
              "另看逐題超時欄，耗時來自 H200。"]
    lines.extend(["", "實際產生結果的 Slurm jobs：" + "、".join(sorted(producers)) + "。"])
    (BENCH/"kvtc-results.md").write_text("\n".join(lines)+"\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
