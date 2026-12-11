"""Summarize paired D2O runs and archived controls for delayed questions."""
import json
import os
import sys
from pathlib import Path

import numpy as np

from full_positions_report import load_rows

BENCH = Path(__file__).resolve().parent
WORK = Path(os.environ["KV_WORK"])
RATES = (5,25,75)
ARMS = [f"{label}_{rate:02}" for rate in RATES for label in ("d2o","d2o_kitty")]
CONDITIONS = ("original_delayed","delayed")


def main():
    job = sys.argv[1]
    sample = json.loads((BENCH/"samples.json").read_text())
    ids = [r["id"] for r in sample]
    groups = {}
    for i,r in enumerate(sample):
        groups.setdefault(r["task"],[]).append(i)
    rng = np.random.default_rng(42)
    draws = np.concatenate([rng.choice(g,(10000,len(g))) for g in groups.values()],axis=1)
    rows_by_cond = {}
    stats = {}
    comparisons = []
    producers = set()
    lines = ["# D2O 與 D2O + Kitty 延後提問實驗","",
             "Qwen3-8B，固定同一批 LongBench-v1 100 題，兩種模板均在文章結尾切斷，還原後才給後續輸入。"
             "每題由全部前綴 query 的因果注意力欄和計算分層預算。對 GQA，先算每個 query head 的時間變異數再取層平均，"
             "四個 query head 的欄和均值用於各 KV head 的選位。按 exp(−variance) 分配跨層預算，各層受序列長度和最小保留數約束。"
             "強制保留前 4、最後 32 個位置，剩餘以累積注意力取 top-k。"
             "每個淘汰位置對保留 K 求最近 cosine 鄰居，以該 KV head 逐題的平均最近相似度為門檻，用 exp(cosine) 加權合併 K 和 V。"
             "這是 D2O 的 prefill 階段；比賽的還原後解碼由評測器執行。"
             " [D2O 論文第 4 節](https://arxiv.org/html/2406.13035v3#S4)","",
             "兩組共享相同的保留位置與合併結果。D2O 以 bf16 + DEFLATE level 1 無損封裝；"
             "D2O + Kitty 沿用凍結的 Kitty 配方，每個 head 16 個 K 通道 INT4、112 個 INT2，V 為 INT2，"
             "最後 8 個保留位置使用合併後 bf16，再做 DEFLATE。各版本都只需 compress.py。"
             "計時將共用的前綴處理、統計及合併時間各自計入對應版本。","","| 模板 | 版本 | 得分總和 | Performance | 壓縮率 | 段落檢索 /10 | codec 平均秒 | 全流程平均 / 最大秒 | >60 秒 | 峰值 GiB |",
             "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|"]
    baseline = ("identity","full_kitty","historical_5pct_kitty")
    for cond in CONDITIONS:
        past=WORK/"prompt-audit"
        orig=load_rows(past/"1006220",cond,ids)
        hist=load_rows(past/("1006156" if cond=="original_delayed" else "1006136"),cond,ids)
        rows = rows_by_cond[cond] = load_rows(WORK/"d2o"/job,cond,ids)
        for r,old,control in zip(rows,orig,hist,strict=True):
            assert all(r[k]==old[k]==control[k] for k in ("id","task","ref_score","cut","length","raw"))
            assert old["reference"]==control["identity"]["prediction"]
            producers.add(r["producer_job"])
            r.update(identity=control["identity"],full_kitty=old["full_kitty"],
                     historical_5pct_kitty=control["kitty"])
            for rate in RATES:
                a,b=(r[f"{name}_{rate:02}"] for name in ("d2o","d2o_kitty"))
                assert a["lengths"]==b["lengths"]
                assert sum(a["lengths"])==round(36*r["cut"]*rate/100)
        ref = np.array([r["ref_score"] for r in rows])
        for name in (*baseline,*ARMS):
            vals=[r[name] for r in rows]
            scores=np.array([v["score"] for v in vals])
            ratio=sum(r["raw"] for r in rows)/sum(v["bytes"] for v in vals)
            perf=100*scores.sum()/ref.sum()
            stats[cond,name]=(perf,ratio)
            ret=sum(v["score"] for r,v in zip(rows,vals) if r["task"].startswith("passage_retrieval_"))
            timing="— | — | —"
            codec=f'{np.mean([v["codec_s"] for v in vals]):.2f}' if "codec_s" in vals[0] else "—"
            if "total_s" in vals[0]:
                times=np.array([v["total_s"] for v in vals])
                timing=f'{times.mean():.2f} / {times.max():.2f} | {(times>60).sum()} | {max(v["peak"] for v in vals)/2**30:.2f}'
            lines.append(f"| {cond} | {name} | {scores.sum():.2f} | {perf:.2f}% | {ratio:.2f}× | {ret:.2f} | {codec} | {timing} |")
        for rate in RATES:
            a,b=f"d2o_kitty_{rate:02}",f"d2o_{rate:02}"
            delta=np.array([r[a]["score"]-r[b]["score"] for r in rows])
            lo,hi=np.percentile(100*delta[draws].sum(1)/ref[draws].sum(1),[2.5,97.5])
            comparisons.append(f"| {cond} | {rate}% | {100*delta.sum()/ref.sum():+.2f} | [{lo:+.2f}, {hi:+.2f}] |")
    lines.extend(["","加入 Kitty 的配對 Performance 差值，使用任務分層 bootstrap 10,000 次，單位為百分點。","",
                  "| 模板 | 保留率 | 差值 | 95% 區間 |","|---|---:|---:|---:|",*comparisons])
    subset=[i for i in range(len(ids)) if all(4096<=rows_by_cond[c][i]["cut"]<=16384 for c in CONDITIONS)]
    lines.extend(["",f"兩種模板壓縮前綴均為 4k–16k 的共同 {len(subset)} 題。","",
                  "| 版本 | 原版 Performance | 精簡 Performance |","|---|---:|---:|"])
    for a in (*baseline,*ARMS):
        values=[]
        for c in CONDITIONS:
            rows=[rows_by_cond[c][i] for i in subset]
            values.append(100*sum(r[a]["score"] for r in rows)/sum(r["ref_score"] for r in rows))
        lines.append(f"| {a} | {values[0]:.2f}% | {values[1]:.2f}% |")
    lines.extend(["","實際層級分配，每題計算有多少層達到上下限後再取 100 題平均；同保留率的兩版本共用分配。","",
                  "| 模板 | 保留率 | 保留全部位置的層數 /36 | 僅保留前 4 與後 32 的層數 /36 |",
                  "|---|---:|---:|---:|"])
    for c in CONDITIONS:
        for rate in RATES:
            rows=rows_by_cond[c]
            name=f"d2o_{rate:02}"
            full=np.mean([sum(n==r["cut"] for n in r[name]["lengths"]) for r in rows])
            floor=np.mean([sum(n==36 for n in r[name]["lengths"]) for r in rows])
            lines.append(f"| {c} | {rate}% | {full:.2f} | {floor:.2f} |")
    passing=[a for a in ARMS if all(stats[c,a][0]>=95 for c in CONDITIONS)]
    passing.sort(key=lambda a:(round(stats[CONDITIONS[0],a][1],2),stats[CONDITIONS[0],a][0]),reverse=True)
    lines.extend(["","雙模板皆達 95 的新版本按原版壓縮率排序："+("、".join(passing) if passing else "無")+"。",
                  "",f"Slurm 評測 jobs：{', '.join(sorted(producers))}。逐題檔案在 `{WORK/'d2o'/job}`。"])
    (BENCH/"d2o-results.md").write_text("\n".join(lines)+"\n")
    print("\n".join(lines))


if __name__=="__main__":
    main()
