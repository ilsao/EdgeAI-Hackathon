"""Paired finite sample sensitivity. Summarize frozen results without running a codec."""
import json
from pathlib import Path
import numpy as np
from config import read,save,sha
from dispatch import POOL
from report import audit
from prompt import locked, LB_HASH
from dashboard import render

BASE="v13_r180"
BF="matched"
ROOT=POOL/"results"
SEED=180624
COUNT=20000
SIZE=30

def sampled(rng,n):
    # Uniform ordered draw without replacement in each row, in bounded chunks.
    assert n>=SIZE
    out=np.empty((COUNT,SIZE),dtype=np.int32)
    for j in range(0,COUNT,500):
        x=rng.random((min(500,COUNT-j),n))
        out[j:j+len(x)]=np.argpartition(x,SIZE-1,axis=1)[:,:SIZE]
    return out

def load_cases(tag,names,complete):
    folder=ROOT/tag
    spec=read(folder/"run.json")
    assert spec["split"]=="replication" and spec["parts"]==16
    assert set(names)==set(spec["names"]) and bool(spec.get("prompt"))==complete
    if not complete:
        info,rows=audit(tag)
        assert info["files"]==locked(names)
    else:
        summary=read(folder/"summary.json")
        rows=[]
        for j in range(16):
            shard=read(folder/f"{j}.json")
            assert shard["part"]==j and shard["files"]==summary["files"]
            rows.extend(shard["rows"])
        assert summary["files"]==locked(names)
    assert len(rows)==600 and len({r["id"] for r in rows})==600
    assert all(set(r["scores"])==set(names+[BF]) for r in rows)
    return sorted(rows,key=lambda r:r["id"])

def panels(rows,names,index):
    def totals(name,key):
        return np.array([r["scores"][name][key] for r in rows],dtype=float)[index].sum(1)
    def costs(name,key):
        return np.array([r["cost"][name][key] for r in rows],dtype=np.int64)[index].sum(1)
    def band(x):
        return np.quantile(x,[.05,.5,.95]).tolist()
    raw=costs(BASE,"raw")
    result={}
    for key in ("exact","contains","normalized","f1"):
        base=totals(BF,key)
        good=base>0
        ref=totals(BASE,key)
        record=dict(valid=int(good.sum()),bf16=band(base[good]),candidates={})
        for name in names:
            y=totals(name,key)
            assert np.array_equal(raw,costs(name,"raw"))
            rate=raw[good]/costs(name,"size")[good]
            perf=100*y[good]/base[good]
            gap=100*(y[good]-ref[good])/base[good]
            record["candidates"][name]=dict(
                performance=band(perf),ratio=band(rate),gap=band(gap),
                above95=float(np.mean(perf>=95)),
                win=float(np.mean(gap>0)),tie=float(np.mean(gap==0)),loss=float(np.mean(gap<0)),
                within=float(np.mean(gap>=-.2)),joint=float(np.mean(
                    (perf>=95)&(gap>=-.2)&(y[good]>=.998*ref[good])&(np.round(rate,2)>387.68))))
        result[key]=record
    return result

def markdown(table):
    lines=["# 每次只抽 30 題會看到什麼","",
           f"從固定 600 題代理複驗集均勻抽 {COUNT:,} 組。每組 30 個不同題號，所有版本、提問方式與指標共用相同題號。"
           "各組重算總得分比和總 bytes 比。區間為模擬組的第 5 至第 95 百分位，"
           "只說明這份清單對抽樣的敏感程度。組間可以重複題號，這些百分比無法估計官方通過率。","",
           "達標同時要求 Performance 至少 95、相對 v13 的降幅同時不超過 0.2 個百分點及相對 0.2%，以及壓縮率取到小數第二位後高於 387.68×。"
           "分母為零的組不納入。下列高、同、低是與同組 v13 的分數比較，零差距以實際浮點結果判定。",""]
    def show(v):
        lo,mid,hi=v
        return f"{mid:.2f} [{lo:.2f}, {hi:.2f}]"
    for mode,title in [("delayed","延後提問"),("prompt","完整提問")]:
        lines.extend([f"## {title}","",
            "| 指標 | 有效組數 | 版本 | Performance 中位數 [區間] | 壓縮率中位數 | 高／同／低 (%) | ≥95 (%) | 同時達標 (%) |",
            "|---|---:|---|---:|---:|---:|---:|---:|"])
        for metric,data in table[mode].items():
            for name,v in data["candidates"].items():
                head="／".join(f"{v[key]*100:.1f}" for key in ("win","tie","loss"))
                lines.append(f"| {metric} | {data['valid']} | `{name}` | {show(v['performance'])} | "
                             f"{v['ratio'][1]:.2f}× | {head} | {v['above95']*100:.1f} | {v['joint']*100:.1f} |")
        lines.append("")
    return "\n".join(lines)

def run(task,model,tok):
    names=task["names"]
    d=ROOT/task["tag"]
    if "dashboard" in task:
        first,second=[read(ROOT/t/"summary.json") for t in task["dashboard"]]
        assert first["files"]==second["files"]==locked(names)
        assert first["mode"]=="delayed" and first["all"]["questions"]==624
        assert second["split"]=="lb" and second["n"]==156 and second["plan"]==LB_HASH
        assert second["protocol"]=="complete_chat_replay_n_minus_1"
        (d/"index.html").write_text(render(first,second),encoding="utf-8")
    if "delayed" not in task:return
    a,b=load_cases(task["delayed"],names,False),load_cases(task["prompt"],names,True)
    assert [(r["id"],r["kind"]) for r in a]==[(r["id"],r["kind"]) for r in b]
    ix=sampled(np.random.default_rng(SEED),len(a))
    table=dict(seed=SEED,count=COUNT,size=SIZE,source=sha(Path(__file__)),files=locked(names),
               delayed=panels(a,names,ix),prompt=panels(b,names,ix))
    save(d/"summary.json",table)
    (d/"report.md").write_text(markdown(table),encoding="utf-8")
