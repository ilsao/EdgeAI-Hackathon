"""Paired audit and ratio-of-totals reporting for completed formal shards."""
import json
import math
import numpy as np
from config import DATA,read,save,sha
from dispatch import POOL

def audit(tag):
    root=POOL/"results"/tag
    spec=read(root/"run.json")
    assert spec["kind"]=="formal" and spec["parts"]==16
    parts=[read(root/f"{i}.json") for i in range(16)]
    first=parts[0]
    manifest=[]
    rows=[]
    for i,p in enumerate(parts):
        assert p["part"]==i and p["split"]==spec["split"]
        for field in ("files","plan","source"):
            assert p[field]==first[field]
        manifest.append(dict(job=p["job"],host=p["host"],part=i,sha=sha(root/f"{i}.json")))
        for row in p["rows"]:
            assert set(row["cost"])==set(spec["names"])
            for cost in row["cost"].values():
                assert cost["raw"]==147456*row["cut"] and 0<cost["size"]<=2*cost["raw"]
            rows.append(row)
    assert len({r["id"] for r in rows})==len(rows)
    if spec["split"]=="lbdev":
        expected=read(POOL/"results/lbdev/plan.json")
    elif spec["split"]=="lb":
        from lbplan import MANIFEST
        expected=read(MANIFEST)["rows"]
    else:
        expected=read(DATA/spec["split"]/"plan.json")
    assert {(r["id"],r["cut"]) for r in rows}=={(r["id"],r["cut"]) for r in expected}
    info=dict(tag=tag,split=spec["split"],manifest=manifest,source=first["source"],plan=first["plan"],files=first["files"])
    return info,rows

def merged(tags):
    meta=[]
    by_id={}
    for tag in tags:
        info,rows=audit(tag)
        if meta:
            assert info["plan"]==meta[0]["plan"]
        meta.append(info)
        for row in rows:
            current=by_id.setdefault(row["id"],dict(id=row["id"],cut=row["cut"],kind=row["kind"],scores={},cost={}))
            for name,data in row["scores"].items():
                if name in current["scores"]:
                    assert data==current["scores"][name]
                else:
                    current["scores"][name]=data
            current["cost"].update(row["cost"])
    return meta,list(by_id.values())

def ratio(s,b):
    return round(100*s/b,6) if b else None

def summarize(rows,metric,keys,base="matched"):
    def values(key,score):
        return np.array([r["scores"][key][score] for r in rows],dtype=np.float64)
    v13="v13_r180"
    out={}
    for key in rows[0]["scores"]:
        val=dict(n=len(rows))
        for k in keys:
            if k not in rows[0]["scores"][key]:continue
            a=values(base,k)
            b=values(key,k)
            val[k]=dict(sum=math.fsum(b),base=math.fsum(a),performance=ratio(math.fsum(b),math.fsum(a)),retained=int(((a==1)&(b==1)).sum()),correct=int((a==1).sum()),lost=int((b<a).sum()),gained=int((b>a).sum()))
        if "agreement" in rows[0]["scores"][key]:
            val["agreement"]=values(key,"agreement").mean().item()
        if key in rows[0]["cost"]:
            cost=[r["cost"][key] for r in rows]
            fields=["pre","compress","dump","load","restore","decode"]
            phases=np.array([[c[m] for m in fields] for c in cost])
            times=phases.sum(1)
            raw=sum(c["raw"] for c in cost)
            size=sum(c["size"] for c in cost)
            ratios=[c["raw"]/c["size"] for c in cost]
            peak=max(max(c["encode_peak"],c["decode_peak"]) for c in cost)
            val.update(raw=raw,size=size,ratio=raw/size,min_ratio=min(ratios),phase_mean=dict(zip(fields,phases.mean(0).tolist())),time_mean=float(times.mean()),time_max=float(times.max()),time95=float(np.quantile(times,.95)),max_encode=float(phases[:,:3].sum(1).max()),max_restore=float(phases[:,3:5].sum(1).max()),peak_gib=peak/2**30)
            if all("forced_tokens" in c for c in cost):
                i=int(times.argmax())
                fields=["pre","compress","dump","load","restore","question_seconds","continuation_seconds","forced_tokens","additional_steps"]
                val["slowest"]=dict(id=rows[i]["id"],kind=rows[i]["kind"],cut=rows[i]["cut"],**{k:cost[i][k] for k in fields})
                val["longest_suffix"]=max(c["forced_tokens"] for c in cost)
                val["longest_generation"]=max(c["additional_steps"]+1 for c in cost)
        if v13 in rows[0]["scores"]:
            diff=values(key,metric)-values(v13,metric)
            val["vs_v13"]=dict(delta=math.fsum(diff),delta_pp=ratio(math.fsum(diff),math.fsum(values(base,metric))),loss=int((diff<0).sum()),gain=int((diff>0).sum()))
        out[key]=val
    return out

def intervals(rows,metric):
    rng=np.random.default_rng(180395)
    index=np.empty((5000,len(rows)),dtype=np.int32)
    tasks=sorted(set(r["kind"] for r in rows))
    for name in tasks:
        where=[i for i,r in enumerate(rows) if r["kind"]==name]
        index[:,where]=rng.choice(where,(len(index),len(where)))
    def sums(name):
        return np.array([r["scores"][name][metric] for r in rows])[index].sum(1)
    base=sums("matched")
    prior=sums("v13_r180")
    return {name:np.percentile(100*(sums(name)-prior)[base>0]/base[base>0],[2.5,97.5]).tolist() for name in rows[0]["cost"]}

def run(task,model,tok):
    meta,rows=merged(task["runs"])
    lb=meta[0]["split"] in ("lbdev","lb")
    metric="lb" if lb else "exact"
    keys=["lb","exact","contains","f1"] if lb else ["exact","contains","normalized","f1"]
    out=dict(meta=meta,n=len(rows),metric=metric,all=summarize(rows,metric,keys))
    out["by_task"]={k:summarize([r for r in rows if r["kind"]==k],metric,keys) for k in sorted({r["kind"] for r in rows})}
    if "v13_r180" in out["all"]:
        out["ci95_vs_v13"]=intervals(rows,metric)
    if "full" in out["all"]:
        out["vs_full"]=summarize(rows,metric,keys,"full")
    if "trec" in out["by_task"]:
        out["excluding_trec"]=summarize([r for r in rows if r["kind"]!="trec"],metric,keys)
    groups={}
    for r in rows:
        groups.setdefault("4-8" if r["cut"]<8192 else ("8-12" if r["cut"]<12288 else "12-16"),[]).append(r)
    out["by_length"]={name:summarize(rs,metric,keys) for name,rs in groups.items()}
    save(POOL/"results"/task["tag"]/"summary.json",out)
    print(task["runs"],{n:(v[metric]["performance"],v.get("ratio"),v.get("time_max")) for n,v in out["all"].items()})
