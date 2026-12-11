"""Audit disjointness and publish the fresh preset confirmation with its matched control."""
import csv
import hashlib
import json
import os
import sys
from collections import defaultdict

import numpy as np

from report import DEST, OUT, ROOT, load


def read(path):
    return json.loads(path.read_text())


def audit_splits():
    sets=[read(OUT.parent/"manifest.json"),read(OUT/"holdout.json"),read(OUT/"confirm-set.json")]
    hashes={}
    for task in {r["task"] for rows in sets for r in rows}:
        wanted={r["id"] for rows in sets for r in rows if r["task"]==task}
        for line in (OUT.parent/"data"/(task+".jsonl")).open():
            src=json.loads(line)
            if src["_id"] in wanted:
                text=" ".join(src["context"].split()).encode()
                hashes[src["_id"]]=hashlib.sha256(text).hexdigest()
    ids=[{r["id"] for r in rows} for rows in sets]
    checks=[{hashes[i] for i in group} for group in ids]
    assert all(len(g)==100 for g in ids)
    for i in range(3):
        for j in range(i):
            assert ids[i].isdisjoint(ids[j]) and checks[i].isdisjoint(checks[j])
    (DEST/"confirmation-ids.json").write_text(json.dumps([
        dict(id=r["id"],task=r["task"],context_sha256=hashes[r["id"]]) for r in sets[-1]
    ],indent=2))
    return sets[-1]


def main():
    manifest=audit_splits()
    dev=read(DEST/"dev.json")
    primary=read(DEST/"holdout.json")
    confirmed=read(DEST/"confirmation.json")
    stress=read(OUT/"stress-extension.json")
    (DEST/"stress-extension.json").write_text(json.dumps(stress,indent=2,ensure_ascii=False))
    frozen=read(DEST/"extension-frozen.json")
    base,new=frozen["arms"]
    paths=ROOT/"highrate/candidates/extreme_v2"
    hashes=read(DEST/"extension-hashes.json")
    for f in ("compress.py","assets.pt"):
        assert hashes[f]==hashlib.sha256((paths/f).read_bytes()).hexdigest()
    rows=load(sys.argv[1])
    labels={r["id"]:r["answers"] for r in manifest}
    assert {r["id"] for r in rows}==set(labels)
    ref=np.array([r["ref_score"] for r in rows])
    samples=defaultdict(list)
    for i,r in enumerate(rows):samples[r["task"]].append(i)
    rng=np.random.default_rng(9321)
    draws=np.concatenate([rng.choice(ix,(4000,len(ix))) for ix in samples.values()],1)
    change=np.array([r[new]["score"]-r[base]["score"] for r in rows])
    low,high=np.percentile(100*change[draws].sum(1)/ref[draws].sum(1),[2.5,97.5])
    text=["# 極限版確認實驗", "",
          "每批 100 題。已驗證開發集、第一留出集及第二留出集之間的題目 ID 與標準化文章雜湊交集均為零。三個追加配置只改變全域保留率，選擇規則在開發作業開始前寫入 extension-selection.json。新候選與競爭版一同接受第二次獨立驗證。","",
          "| 配置 | 開發比率 / P | 第一留出比率 / P | 第二留出比率 / P（95% 區間） | 檢索 | 秒 平均 / P95 / 最大 | 峰值 GiB | 16k 秒 |",
          "|---|---:|---:|---:|---:|---:|---:|---:|"]
    for name in (base,new):
        a,b=dev[name],confirmed[name];old=primary.get(name)
        middle=f"{old['ratio']:.2f}× / {old['perf']:.2f}%" if old else "未測"
        text.append(f"| {name} | {a['ratio']:.2f}× / {a['perf']:.2f}% | {middle} | {b['ratio']:.2f}× / {b['perf']:.2f}% ({b['interval'][0]:.2f}–{b['interval'][1]:.2f}) | {b['retrieval']:.2f}/{b['retrieval_n']} | {b['mean']:.2f} / {b['p95']:.2f} / {b['worst']:.2f} | {b['peak']:.2f} | {stress[name]['total_s']:.2f} |")
    primary_rows=load(sys.argv[2])
    combined=primary_rows+rows
    combined_refs=np.array([r['ref_score'] for r in combined])
    combined_scores=np.array([r[base]['score'] for r in combined])
    strata=defaultdict(list)
    for i,r in enumerate(combined):strata[(i//100,r['task'])].append(i)
    boot=np.concatenate([rng.choice(ix,(4000,len(ix))) for ix in strata.values()],1)
    interval=np.percentile(100*combined_scores[boot].sum(1)/combined_refs[boot].sum(1),[2.5,97.5])
    wire=sum(r[base]['bytes'] for r in combined)
    raw=sum(r['raw'] for r in combined)
    result=dict(arm=base,n=len(combined),ratio=raw/wire,performance=100*combined_scores.sum()/combined_refs.sum(),
                interval=interval.tolist(),raw_bytes=raw,serialized_bytes=wire,
                worst=max(r[base]['total_s'] for r in combined),retrieval=sum(r[base]['score'] for r in combined if r['task'].startswith('passage_retrieval')),
                retrieval_n=sum(r['task'].startswith('passage_retrieval') for r in combined))
    (DEST/'competitive-200.json').write_text(json.dumps(result,indent=2))
    text+=['',f"共同對照 {base} 在兩個留出集合計 200 題的壓縮率為 {result['ratio']:.2f}×，Performance 為 {result['performance']:.2f}%（依留出批次與任務分層的 95% bootstrap 區間 {interval[0]:.2f}–{interval[1]:.2f}），檢索 {result['retrieval']:.0f}/{result['retrieval_n']}。"]
    d=confirmed[new]; parts=d["parts"]; assert sum(parts)==d["wire"]
    text+=["",f"第二留出集配對結果：新候選相對 {base} 的 Performance 變化為 {100*change.sum()/ref.sum():+.2f} 個百分點（分層 bootstrap 95% 區間 {low:+.2f} 到 {high:+.2f}）。實際總封裝 bytes 變化為 {100*(d['wire']/confirmed[base]['wire']-1):+.2f}%。",
           "",f"新候選的完整序列化量為 {d['wire']:,} bytes，{16/d['ratio']:.3f} bits／原始 KV 元素。位置差、首尾、K codes、V codes、K scales、V scales、torch.save metadata 的 bytes 依序為 {parts}。第二輪各任務得分與逐題 prediction 見 confirmation-tasks.csv、confirmation-samples.csv。","",
           "| 配置 | 整串相等題數／BF16 | 含參考答案題數／BF16 |","|---|---:|---:|"]
    def count(name):
        exact=hit=0
        for r in rows:
            pred=r["reference"] if name=="reference" else r[name]["prediction"]
            pred=" ".join(pred.casefold().split())
            answers=[" ".join(a.casefold().split()) for a in labels[r["id"]] if a.strip()]
            exact+=pred in answers;hit+=any(a in pred for a in answers)
        return exact,hit
    ax,bx=count("reference")
    for name in (base,new):
        a,b=count(name);text.append(f"| {name} | {a}/{ax} | {b}/{bx} |")
    with (DEST/"confirmation-reference.csv").open("w") as f:
        w=csv.writer(f);w.writerow(["id","task","score","bf16_prediction"])
        for r in rows:w.writerow([r["id"],r["task"],r["ref_score"],r["reference"]])
    text+=["","Slurm 作業為追加開發 1013117、確認集凍結 1013119、候選凍結 1013120、確認評估 1013121、16k 壓測 1013122。"]
    (DEST/"extension-summary.md").write_text("\n".join(text)+"\n")
    print("\n".join(text[:10]))


if __name__=="__main__":
    main()
