"""Paired report for four frozen paper configurations on delayed-question LongBench."""
import json
import os
import sys
from pathlib import Path

import numpy as np
import torch

from full_positions_report import load_rows


def main(job):
    bench=Path(__file__).resolve().parent
    work=Path(os.environ["KV_WORK"])
    sample=json.loads((bench/"samples.json").read_text())
    ids=[r["id"] for r in sample]
    strata={}
    for i,row in enumerate(sample):
        strata.setdefault(row["task"],[]).append(i)
    rng=np.random.default_rng(42)
    draws=np.concatenate([rng.choice(g,(10000,len(g))) for g in strata.values()],axis=1)
    labels={"identity":"完整 bf16","full_kitty":"全位置純 Kitty","xkv":"xKV","puzzlekv":"PuzzleKV",
            "razor":"RazorAttention","razor_kitty":"RazorAttention + Kitty"}
    masks=torch.load(bench.parent/"diagnostic_submissions/razor/assets.pt",weights_only=True)["retrieval"]
    lines=["# xKV、PuzzleKV、RazorAttention 延後提問對照","",
           "固定同一批 LongBench-v1 100 題，使用原版與精簡模板，都是先壓縮文章、跨程序還原後才詢問。"
           "完整 bf16 及全位置 Kitty 直接重用歷史逐題資料。新配置均以 bf16 保存浮點因子或 KV，"
           "RazorAttention + Kitty 對保留 KV 額外量化，四組均有 DEFLATE level 1 無損封裝。","",
           "- xKV 每四層沿特徵軸聯合分解，K 使用 pre-RoPE 座標，V 直接分解。K/V rank 384/576。"
           "使用固定種子的隨機化截斷 SVD、16 個額外方向及一次 power iteration。解碼前整段重建。[xKV](https://arxiv.org/abs/2503.18893)",
           "- PuzzleKV 每層每個 head 各自分 32-token page，K/V rank 16/14。以 32×32 Gram 矩陣取主子空間。"
           "第一頁、最近完整頁與末尾未滿頁保留 bf16，K 在 post-RoPE 座標分解。解碼前整段重建。[PuzzleKV](https://arxiv.org/abs/2608.23843)",
           f"- 兩個 Razor 組共用 retrieval mask（{int(masks.sum())}/288 KV heads）。合成探測使用固定 seed 42，"
           "2500 個不同隨機 token 重複四次，取 induction 前 14% 或 echo 前 1% 的 query heads，"
           "同 GQA 群組只要有一個入選即保留該 KV head 全文。其餘保留開頭 4 個、最近 max(4000,⌊S/5⌋) 個，"
           "並儲存中段平均 K/V。還原時複製補償向量，使標準 softmax 等價於論文式 (5) 的 multiplicity。"
           "因此儲存節省可以計量，解碼時仍使用完整長度的 KV。[RazorAttention](https://arxiv.org/abs/2407.15891)",
           "- Kitty 使用已凍結的每頁 16 個 INT4、112 個 INT2 K 通道，V 為 INT2，保留序列末 8 個位置使用 bf16。","",
           "| 模板 | 配置 | 得分總和 | Performance | 壓縮率 | 段落檢索 /10 | codec 平均秒 | 全流程平均 / 最大秒 | >60 秒 | peak GiB |",
           "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|"]
    ordered={}
    metrics={}
    intervals=[]
    producers=set()
    for condition in ("original_delayed","delayed"):
        current=load_rows(work/"papers"/job,condition,ids)
        previous=load_rows(work/"prompt-audit/1006220",condition,ids)
        control=load_rows(work/"prompt-audit"/("1006156" if condition=="original_delayed" else "1006136"),condition,ids)
        for r,old,base in zip(current,previous,control,strict=True):
            assert all(r[k]==old[k]==base[k] for k in ("id","length","task","cut","raw","ref_score"))
            assert base["identity"]["prediction"]==old["reference"]
            r.update(identity=base["identity"],full_kitty=old["full_kitty"])
            producers.add(r["producer_job"])
        ordered[condition]=current
        ref=np.array([r["ref_score"] for r in current])
        for key,label in labels.items():
            vals=[r[key] for r in current]
            pts=sum(v["score"] for v in vals)
            ratio=sum(r["raw"] for r in current)/sum(v["bytes"] for v in vals)
            perf=100*pts/ref.sum()
            metrics[condition,key]=perf,ratio
            retrieval=sum(v["score"] for r,v in zip(current,vals) if r["task"].startswith("passage_retrieval_"))
            timing="— | — | —"
            codec=f'{np.mean([v["codec_s"] for v in vals]):.2f}' if "codec_s" in vals[0] else "—"
            if "total_s" in vals[0]:
                times=np.array([v["total_s"] for v in vals])
                timing=f'{times.mean():.2f} / {times.max():.2f} | {(times>60).sum()} | {max(v["peak"] for v in vals)/2**30:.2f}'
            lines.append(f"| {condition} | {label} | {pts:.2f} | {perf:.2f}% | {ratio:.2f}× | {retrieval:.2f} | {codec} | {timing} |")
        for key,comp in (("razor_kitty","razor"),("razor_kitty","full_kitty"),("xkv","identity"),("puzzlekv","identity")):
            delta=np.array([r[key]["score"]-r[comp]["score"] for r in current])
            lo,hi=np.percentile(100*delta[draws].sum(1)/ref[draws].sum(1),[2.5,97.5])
            intervals.append(f"| {condition} | {labels[key]} − {labels[comp]} | {100*delta.sum()/ref.sum():+.2f} | [{lo:+.2f}, {hi:+.2f}] |")
    lines+=["","配對 Performance 差值以百分點表示，95% 區間以任務分層 bootstrap 10,000 次估計。","",
            "| 模板 | 比較 | 差值 | 95% 區間 |","|---|---|---:|---:|",*intervals]
    subset=[i for i in range(100) if all(4096<=rows[i]["cut"]<=16384 for rows in ordered.values())]
    lines+=["",f"兩種模板的壓縮前綴皆在 4k–16k 的共同子集有 {len(subset)} 題。","",
            "| 配置 | 原版 Performance | 精簡 Performance |","|---|---:|---:|"]
    for key,label in labels.items():
        pair=[]
        for rows in ordered.values():
            pair.append(100*sum(rows[i][key]["score"] for i in subset)/sum(rows[i]["ref_score"] for i in subset))
        lines.append(f"| {label} | {pair[0]:.2f}% | {pair[1]:.2f}% |")
    passing=[k for k in labels if all(metrics[c,k][0]>=95 for c in ordered)]
    passing.sort(key=lambda k:(round(metrics["original_delayed",k][1],2),metrics["original_delayed",k][0]),reverse=True)
    lines+=["","兩模板皆達 95 的配置依原版壓縮率排序："+"、".join(labels[k] for k in passing)+"。",
            "",f"Slurm 評測作業：{', '.join(sorted(producers))}。逐題資料：`{work/'papers'/job}`。"]
    (bench/"papers-results.md").write_text("\n".join(lines)+"\n")
    print("\n".join(lines))


if __name__=="__main__":
    main(sys.argv[1])
