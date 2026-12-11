"""Collect all blind results and package three distinct submission-ready operating points."""
import csv
import hashlib
import json
import shutil
from collections import defaultdict

import numpy as np

from report import ROOT,DEST,OUT,load,frontier
from extension_report import audit_splits
from paths import VARIANTS


SPLITS={"A":["1013034","1013076","1013403"],"B":["1013121","1013188","1013376"],"C":["1013212"]}


def read(path):
    return json.loads(path.read_text())


def score_joint(rows, name):
    ref=np.array([r["ref_score"] for r in rows])
    points=np.array([r[name]["score"] for r in rows])
    raw=sum(r["raw"] for r in rows)
    wire=sum(r[name]["bytes"] for r in rows)
    times=np.array([r[name]["total_s"] for r in rows])
    retrieval=[r for r in rows if r["task"].startswith("passage_retrieval")]
    groups=defaultdict(list)
    for i,r in enumerate(rows):groups[(r["split"],r["task"])].append(i)
    rng=np.random.default_rng(92421)
    draws=np.concatenate([rng.choice(i,(4000,len(i))) for i in groups.values()],axis=1)
    interval=np.percentile(100*points[draws].sum(1)/ref[draws].sum(1),[2.5,97.5])
    parts=[r[name].get("parts") for r in rows]
    breakdown=[]
    if parts[0]:
        breakdown=np.sum(parts,axis=0).tolist()
        breakdown.append(wire-sum(breakdown))
    return dict(n=len(rows),ratio=raw/wire,perf=100*points.sum()/ref.sum(),interval=interval.tolist(),
                retrieval=sum(r[name]["score"] for r in retrieval),retrieval_n=len(retrieval),
                mean=times.mean(),p95=np.percentile(times,95),worst=times.max(),timeouts=int((times>60).sum()),
                peak=max(r[name]["peak"] for r in rows)/2**30,raw=raw,wire=wire,parts=breakdown,
                splits=sorted({r["split"] for r in rows}))


def main():
    audit_splits()
    earlier=set()
    tasks=set()
    for filename in ("manifest.json","highrate_v1/holdout.json","highrate_v1/confirm-set.json"):
        group=read(OUT.parent/filename)
        earlier.update(r["id"] for r in group)
        tasks.update(r["task"] for r in group)
    final=read(OUT/"audit-set.json")
    needed=earlier|{r["id"] for r in final}
    h={}
    for task in tasks|{r["task"] for r in final}:
        for line in (OUT.parent/"data"/(task+".jsonl")).open():
            r=json.loads(line)
            if r["_id"] in needed:h[r["_id"]]=hashlib.sha256(" ".join(r["context"].split()).encode()).hexdigest()
    new_ids={r["id"] for r in final}
    assert len(new_ids)==100 and len(earlier)==300 and new_ids.isdisjoint(earlier)
    assert {h[i] for i in new_ids}.isdisjoint(h[i] for i in earlier)
    (DEST/"audit-ids.json").write_text(json.dumps([dict(id=r["id"],task=r["task"],sha256=h[r["id"]]) for r in final],indent=2))
    observations=defaultdict(list); stages={}
    for label,jobs in SPLITS.items():
        stages[label]={}
        for job in jobs:
            rows=load(job)
            for r in rows:r["split"]=label
            arms=[k for k,v in rows[0].items() if isinstance(v,dict) and "total_s" in v]
            for name in arms:
                assert name not in stages[label]
                stages[label][name]=score_joint(rows,name)
                observations[name].extend(rows)
    combined={n:score_joint(rs,n) for n,rs in observations.items()}
    (DEST/"pooled.json").write_text(json.dumps(combined,indent=2))
    dev=read(DEST/"dev.json")
    frozen=read(DEST/"split-frozen.json")
    base_safe="plus3_15"
    fast="plus3_fast"
    checks=read(DEST/"fast-equivalence.json")
    assert all(r["equal"] for r in checks) and {r["length"] for r in checks}=={4096,16384}
    compare={r["id"]:r[base_safe] for r in observations[base_safe]}
    fast_rows=observations[fast]
    identical=sum(r[fast]["prediction"]==compare[r["id"]]["prediction"] for r in fast_rows)
    same_points=sum(r[fast]["score"]==compare[r["id"]]["score"] for r in fast_rows)
    def tsummary(times):
        return {"mean":float(np.mean(times)),"p95":float(np.percentile(times,95)),"max":max(times),"over60":sum(t>60 for t in times)}
    equivalent=observations[base_safe]
    transfer=combined[base_safe]
    (DEST/"conservative-equivalent-quality.json").write_text(json.dumps({
        "A_measured_codec":base_safe,"B_C_matched_codec":fast,"n":len(equivalent),
        "matched_predictions":identical,"matched_n":len(fast_rows),"perf":transfer["perf"],
        "interval":transfer["interval"],"retrieval":transfer["retrieval"],"retrieval_n":transfer["retrieval_n"]},indent=2))
    tbase=tsummary([compare[r["id"]]["total_s"] for r in fast_rows])
    tfast=tsummary([r[fast]["total_s"] for r in fast_rows])
    safe=fast if identical==len(fast_rows) and tfast["mean"]<tbase["mean"] and tfast["max"]<min(60,tbase["max"]) else base_safe
    dev[fast]=dev[base_safe]
    def minimum(n):
        return min(st[n]["perf"] for st in stages.values() if n in st)
    def no_timeout(n):
        return combined[n]["worst"]<60
    def transfer_floor(n):
        # The parallel representation has the same accepted bytes as its serial A control.
        return min(minimum(n),stages["A"][base_safe]["perf"]) if n==fast else minimum(n)
    safer=[safe,frozen["new"]]
    basic=[n for n in safer if transfer_floor(n)>=95 and no_timeout(n)]
    if basic:
        safe=max(basic,key=lambda n:combined[n]["ratio"])
    else:
        safe=max(safer,key=transfer_floor)
    eligible=[n for n,d in combined.items() if 45<=d["ratio"]<=60 and len(d["splits"])>=2]
    passing=[n for n in eligible if minimum(n)>=95 and dev[n]["perf"]>=95 and no_timeout(n)]
    competitive=(max(passing,key=lambda n:combined[n]["ratio"]) if passing else
                 max([n for n in eligible if no_timeout(n)] or eligible,key=minimum))
    roles={"conservative":safe,"competitive":competitive,"extreme":"pluspq_115"}
    manifest={}
    for role,n in roles.items():
        dest=ROOT/"highrate/submissions"/role
        dest.mkdir(parents=True,exist_ok=True)
        manifest[role]={"arm":n}
        for f in ("compress.py","assets.pt"):
            shutil.copyfile(VARIANTS / n / f,dest/f)
            manifest[role][f]=hashlib.sha256((dest/f).read_bytes()).hexdigest()
        assert (dest/"assets.pt").stat().st_size<=100*2**20
        assert (dest/"compress.py").stat().st_size<=2**20
    (DEST/"final-submissions.json").write_text(json.dumps(manifest,indent=2))
    stress=read(OUT/"stress-split.json")
    (DEST/"stress-split.json").write_text(json.dumps(stress,indent=2,ensure_ascii=False))
    reserves=read(OUT/"stress-reserves.json")
    (DEST/"stress-reserves.json").write_text(json.dumps(reserves,indent=2,ensure_ascii=False))
    allstress={**read(DEST/"stress.json"),**read(DEST/"stress-extension.json"),**stress,**reserves}
    text=["# 最終提交候選與跨批次結果","",
          "開發集 100 題。三個獨立留出集各 100 題。四批題目 ID 與標準化文章雜湊兩兩互斥。各欄為原始 BF16 總 bytes／torch.save 總 bytes，以及該批 LongBench-v1 相對 Performance。橫線表示未測。","",
          "| 角色與配置 | 開發 | 留出 A | 留出 B | 留出 C | 留出合計（95% 區間） | 檢索 | 平均 / P95 / 最大秒 | 16k 秒 / GiB |",
          "|---|---:|---:|---:|---:|---:|---:|---:|---:|"]
    def cell(a):return f"{a['ratio']:.2f}× / {a['perf']:.2f}%" if a else "—"
    for role,n in roles.items():
        d=combined[n];stress=allstress.get(n)
        cells=[cell(stage.get(n)) for stage in stages.values()]
        stress_cell=f"{stress['total_s']:.2f} / {stress['peak_allocated']/2**30:.2f}" if stress else "—"
        text.append(f"| {role} · {n} | {cell(dev[n])} | "+" | ".join(cells)+f" | {cell(d)} · {d['n']} 題 ({d['interval'][0]:.2f}–{d['interval'][1]:.2f}) | {d['retrieval']:.1f}/{d['retrieval_n']} | {d['mean']:.2f} / {d['p95']:.2f} / {d['worst']:.2f} | {stress_cell} |")
    text+=["","## 所有盲測配置","", "| 配置 | 留出 A | 留出 B | 留出 C | 跨批次最低 P | 合計 |","|---|---:|---:|---:|---:|---:|"]
    for n,d in sorted(combined.items(),key=lambda t:t[1]["ratio"]):
        text.append("| "+n+" | "+" | ".join(cell(s.get(n)) for s in stages.values())+f" | {minimum(n):.2f}% | {cell(d)} |")
    text+=["","## 相同開發題目的邊際變化","", "| 對照 → 方法 | 序列化 bytes 變化 | Performance 差（百分點） |","|---|---:|---:|"]
    for a,b in [("pq4_130","pluspq_130"),("pluspq_130","pluspq_115"),("reverse20","split20"),
                ("split20","split24"),("split24","split30"),("pluspq_235","split24")]:
        x,y=dev[a],dev[b];text.append(f"| {a} → {b} | {100*(y['wire']/x['wire']-1):+.2f}% | {y['perf']-x['perf']:+.2f} |")
    text+=["","## 提交候選的實測儲存與風險",""]
    for role,n in roles.items():
        d=combined[n];parts=d["parts"]
        text.append(f"- {role} · {n}：{d['raw']:,} → {d['wire']:,} bytes，{16/d['ratio']:.3f} bits／原始元素。位置、首尾 BF16、K codes、V codes、K scales、V scales、torch.save 開銷各為 {parts}。峰值配置 {d['peak']:.2f} GiB，超過 60 秒 {d['timeouts']} 題。")
    manifests={"A":"holdout.json","B":"confirm-set.json","C":"audit-set.json"}
    answers={k:{r["id"]:r["answers"] for r in read(OUT/file)} for k,file in manifests.items()}
    def matches(pred,refs):
        line=" ".join(pred.casefold().split())
        choices=[" ".join(a.casefold().split()) for a in refs if a.strip()]
        return int(line in choices),int(any(a in line for a in choices))
    with (DEST/"string-metrics.csv").open("w") as f:
        w=csv.writer(f);w.writerow(["arm","split","n","exact","bf16_exact","contains","bf16_contains"])
        for n,obs in observations.items():
            for split in combined[n]["splits"]:
                subset=[r for r in obs if r["split"]==split]
                counts=np.sum([[*matches(r[n]["prediction"],answers[split][r["id"]]),*matches(r["reference"],answers[split][r["id"]])] for r in subset],axis=0)
                a,b,c,e=counts;w.writerow([n,split,len(subset),a,c,b,e])
    text+=["","## 58× 的失分來源","",
           "| 批次 | 未壓縮總分 | 壓縮總分 | 遺失總分最多的三個任務（該任務壓縮總分減 BF16） |","|---|---:|---:|---|"]
    for split in ("A","B"):
        n="pluspq_130";subset=[r for r in observations[n] if r["split"]==split]
        by_task=defaultdict(float)
        for r in subset:by_task[r["task"]]+=r[n]["score"]-r["ref_score"]
        largest=", ".join(f"{t} {d:+.2f}" for t,d in sorted(by_task.items(),key=lambda item:item[1])[:3])
        text.append(f"| {split} | {sum(r['ref_score'] for r in subset):.2f} | {sum(r[n]['score'] for r in subset):.2f} | {largest} |")
    text+=["","不同文章會同時改變 BF16 分母與壓縮版的得分。每項任務樣本數有限。整串相等及包含答案的敏感度檢查保存於 string-metrics.csv。"]
    text+=["","## 相同 KV 的平行無損封裝","",
           f"4,096 及 16,384 tokens 的 canonical torch.save 位元及每層解碼張量逐位元相同。B/C 配對的 {len(fast_rows)} 題中，{identical} 題 prediction 完全相同、{same_points} 題得分相同。串行平均 / P95 / 最大 {tbase['mean']:.2f} / {tbase['p95']:.2f} / {tbase['max']:.2f} 秒（{tbase['over60']} 題超時），平行 {tfast['mean']:.2f} / {tfast['p95']:.2f} / {tfast['max']:.2f} 秒（{tfast['over60']} 題超時）。開發集 fast 的壓縮率與分數重用 bit-identical 的串行對照。沿用 A 的相同表示實測答案，300 題合計 Performance 為 {transfer['perf']:.2f}%（95% 區間 {transfer['interval'][0]:.2f}–{transfer['interval'][1]:.2f}），檢索 {transfer['retrieval']:.1f}/{transfer['retrieval_n']}。fast 的耗時只統計直接重測的 B/C。",""]
    text+=["","同一套可提交檔案位於 highrate/submissions 下的三個角色目錄。保守版比較約 31–33× 的已驗證表示，優先要求每批 95 且無超時，再按壓縮率選擇。競爭版限 45–60× 且至少兩批獨立評估，先要求每批達 95 且符合開發與耗時門檻，再選壓縮率最高者。若無及格版本，列出無實測超時者中跨批最低 Performance 最高的風險候選。每個方法的獨立驗證題數隨參與的批次而異。","",
           "A/B 已揭曉後追加的分流 PQ 與有限保留率搜尋只使用原始開發集比較，新方法在新的 C 批驗證。各批逐題、逐任務資料與 attention distortion 分別保存在 holdout、confirmation 與 audit 報告。原始 75× 版在 A 只有 85.39%，保留在 highrate/candidates/extreme。H200 計時與顯存壓測、LongBench 任務評分，以及官方 RTX 5090 與字串評分之間的差異仍影響提交風險。","",
           "Slurm：第二批固定控制 1013188、分流 PQ 開發 1013208、C 凍結 1013209、候選凍結 1013210、C 測試 1013212、直接介面壓測 1013213、bit-exact 稽核 1013374、B 平行無損與分流方法重測 1013376、固定新版在 A 重測 1013403、備選直接壓測 1013445。"]
    (DEST/"submissions.md").write_text("\n".join(text)+"\n")
    print("\n".join(text[:10]))


if __name__=="__main__":
    main()
