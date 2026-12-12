"""Aggregate matched runs, storage, Pareto and paired bootstrap resampled within task."""
import argparse
import csv
import hashlib
import json
import os
from pathlib import Path

import numpy as np

HERE=Path(__file__).resolve().parent
WORK=Path(os.environ["KV_WORK"])
OUT=WORK/"neural_restore"
BASE=HERE.parents[1]/"highrate/submissions/conservative"

def interval(x):
    good=x[np.isfinite(x)]
    return np.round(np.percentile(good,[2.5,97.5]),2).tolist() if len(good) else [None,None]

def write_rows(path,rows):
    keys=dict.fromkeys(k for row in rows for k in row)
    with path.open("w") as stream:
        w=csv.DictWriter(stream,fieldnames=list(keys));w.writeheader();w.writerows(rows)

def report(stage,jobs,manifest,reference=None,include=None):
    expected=json.loads((HERE/manifest).read_text())
    rows={}
    for job in jobs:
        for p in (OUT/"runs"/job).glob("*.json"):
            for r in json.loads(p.read_text()):
                if stage in ("B","C","validation") and not r.get("sealed"):
                    continue
                uid=r["id"]
                if uid in rows:
                    old=rows[uid]
                    assert (old["raw"],old["cut"],old["ref_score"],old["prefix_sha"])==(r["raw"],r["cut"],r["ref_score"],r["prefix_sha"])
                    old["arms"].update(r["arms"])
                else:rows[uid]=r
    assert set(expected)==set(rows),(len(rows),len(expected))
    rows=[rows[x] for x in expected]
    if reference:
        ref={r["id"]:r for p in (WORK/reference).glob("*.json") for r in json.loads(p.read_text())}
        for r in rows:
            orig=ref[r["id"]]
            assert (orig["ref_score"],orig["cut"],orig["raw"])==(r["ref_score"],r["cut"],r["raw"])
            if "plus3_fast" not in r["arms"]:
                arm="plus3_fast" if "plus3_fast" in orig else "plus3_15"
                old=orig[arm]
                r["arms"]["plus3_fast"]={k:old[k] for k in ("bytes","score","prediction","total_s","peak","enc_s")}
                r["arms"]["plus3_fast"]["historical_source"]=arm
    if include:
        for row in rows:
            row["arms"]={a:row["arms"][a] for a in include}
    arms=list(rows[0]["arms"])
    assert all(set(r["arms"])==set(arms) for r in rows)
    refs=np.array([r["ref_score"] for r in rows])
    categories=sorted({r["task"] for r in rows})
    rng=np.random.default_rng(260812)
    splits={t:np.array([i for i,r in enumerate(rows) if r["task"]==t]) for t in categories}
    draws=np.concatenate([rng.choice(ix,(10000,len(ix))) for ix in splits.values()],axis=1)
    den=refs[draws].sum(1)
    base=np.array([r["arms"]["plus3_fast"]["score"] for r in rows])
    dest=HERE/"results"/stage;dest.mkdir(parents=True,exist_ok=True)
    tasks=[];samples=[];stats={};assets=[];ablation=[]
    for name in arms:
        items=[r["arms"][name] for r in rows]
        pts=np.array([it["score"] for it in items])
        assetdir=BASE if name=="plus3_fast" else OUT/"variants"/name.removeprefix("official-")
        entry={"arm":name,"path":str(assetdir)}
        for fn in ("assets.pt","compress.py"):
            data=(assetdir/fn).read_bytes()
            entry[fn+"_bytes"]=len(data);entry[fn+"_sha256"]=hashlib.sha256(data).hexdigest()
        assets.append(entry)
        rates={"raw":sum(r["raw"] for r in rows),"bytes":sum(it["bytes"] for it in items)}
        perf=100*pts.sum()/refs.sum()
        rates.update(n=len(rows),ratio=rates["raw"]/rates["bytes"],perf=perf,
                     delta=100*(pts-base).sum()/refs.sum(),ci=interval(100*pts[draws].sum(1)/den),
                     delta_ci=interval(100*(pts-base)[draws].sum(1)/den),
                     retrieval=sum(p for p,r in zip(pts,rows) if "retrieval" in r["task"]),
                     retrieval_n=sum("retrieval" in r["task"] for r in rows),
                     asset_bytes=entry["assets.pt_bytes"])
        for k in ("enc_s","dec_s","total_s","synth_s","save_s","load_s","gen_s","cpu_peak","peak","restore_bytes"):
            if all(k in it for it in items):
                xs=np.array([it[k] for it in items])
                rates[k]=[float(xs.mean()),float(np.percentile(xs,95)),float(xs.max())]
        rates["timeouts"]=sum(it["total_s"]>60 for it in items)
        stats[name]=rates
        for t,idx in splits.items():
            d=refs[idx].sum()
            tasks.append(dict(arm=name,task=t,n=len(idx),points=pts[idx].sum(),ref=d,
                              perf=100*pts[idx].sum()/d if d else None,delta_points=(pts-base)[idx].sum()))
        for r,w,b in zip(rows,items,base):
            sample=dict(arm=name,id=r["id"],task=r["task"],cut=r["cut"],raw=r["raw"],
                        ref=r["ref_score"],delta_points=w["score"]-b,pref_s=r["pref_s"])
            sample.update(w);samples.append(sample)
    for name in arms:
        controls=["plus3_fast"]
        if "-r" in name and not name.endswith("-r0"):controls.append(name.rsplit("-r",1)[0]+"-r0")
        controls.extend(x for x in ("k10-b3-r0","k15-b16-r0","k10-b16-r0") if x in arms)
        for control in dict.fromkeys(controls):
            if control not in arms or name==control: continue
            d=np.array([r["arms"][name]["score"]-r["arms"][control]["score"] for r in rows])
            ablation.append(dict(arm=name,control=control,pp=100*d.sum()/refs.sum(),
                                 ci=interval(100*d[draws].sum(1)/den),wins=int((d>0).sum()),
                                 ties=int((d==0).sum()),losses=int((d<0).sum()),
                                 byte_change_pct=100*(stats[name]["bytes"]/stats[control]["bytes"]-1)))
    frontier=[a for a,v in stats.items() if not any(w["ratio"]>=v["ratio"] and w["perf"]>=v["perf"]
              and (w["ratio"]>v["ratio"] or w["perf"]>v["perf"]) for w in stats.values())]
    pack=dict(jobs=jobs,manifest=manifest,frontier=frontier,stats=stats)
    (dest/"metrics.json").write_text(json.dumps(pack,indent=2)+"\n")
    for fn,recs in (("samples",samples),("tasks",tasks),("ablation",ablation),("assets",assets)):
        write_rows(dest/(fn+".csv"),recs)
    lines=["# "+stage,"",f"{len(rows)} matched LongBench-v1 cases. Context range {min(r['cut'] for r in rows)}–{max(r['cut'] for r in rows)}. Stratified paired bootstrap, 10,000 draws.","",
           "| Arm | Aggregate ratio | Performance | Δ to plus3_fast [95% CI], pp | Retrieval | H200 seconds mean / P95 / max | GPU peak GiB | >60s |",
           "|---|---:|---:|---:|---:|---:|---:|---:|"]
    for name,w in stats.items():
        ts=" / ".join(f"{v:.2f}" for v in w["total_s"])
        lines.append(f"| {name} | {w['ratio']:.2f}× | {w['perf']:.2f}% | {w['delta']:+.2f} {w['delta_ci']} | {w['retrieval']:.1f}/{w['retrieval_n']} | {ts} | {w['peak'][2]/2**30:.2f} | {w['timeouts']} |")
    lines+=["","Compression–Performance Pareto frontier: "+", ".join(frontier)]
    (dest/"report.md").write_text("\n".join(lines)+"\n")
    print("\n".join(lines))

if __name__=="__main__":
    ap=argparse.ArgumentParser()
    ap.add_argument("stage");ap.add_argument("jobs",nargs="+");ap.add_argument("--ids",default="pilot.json")
    ap.add_argument("--reference");ap.add_argument("--arms",nargs="+")
    args=ap.parse_args();report(args.stage,args.jobs,args.ids,args.reference,args.arms)
