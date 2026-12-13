"""Generate distributions of unlabeled, query-free rate proxies on test prefixes."""
from pathlib import Path
import random
import numpy as np
import torch
from collections import defaultdict
from common import prefill
from config import save,read,DATA
from dispatch import POOL
from profile_kv import module
from teacher import ids
import regress

def spectrum(obj,scores,peak,raw):
    n=len(raw)
    tag=obj.tclass[raw.cpu().long()].cuda()
    mask=(tag==1)
    res=[float(mask.float().mean()), float((tag==2).float().mean())]
    rate=obj.select(scores,.5)[:,:,4:-4]
    p=torch.where(tag[None,None,4:-4]>0,rate*2,rate)
    w=p.flatten().clamp_min(1e-12)
    a=w/w.mean()
    q=lambda b:b.topk((n-8)*32,sorted=True).values
    x=q(a)
    res.extend([float(w.mean()),float(w.square().mean()**.5),float(w.log().mean()),float(a.log().mean())])
    res.extend(float(x[(n-8)*k-1]) for k in (1,3,8,16,24,32))
    for g in (.5,.75,1.,1.25):
        b=a.pow(g)
        res.append(float(x[:16*(n-8)].pow(g).sum()/b.sum()))
    for item in (p,peak[:,:,4:-4]):
        m=item/item.mean(-1,True).clamp_min(1e-9)
        # Diversity, concentration of mass by head and by text position.
        res.extend([float(m.sqrt().mean()),float((m+1e-9).log().mean())])
        pooled=m.clamp_max(50).mean((0,1))
        res.append(float(pooled.std()/pooled.mean()))
        res.append(float((pooled*(tag[4:-4]==1)).sum()/pooled.sum()))
    e=(peak[:,:,4:-4]+1.e-10).log().flatten()
    r=(p+1.e-10).log().flatten()
    res.append(float(((e-e.mean())*(r-r.mean())).mean()/e.std().clamp_min(1e-8)/r.std().clamp_min(1.e-8)))
    return res

@torch.inference_mode()
def run(task,model,tok):
    out=POOL/"results"/task["tag"]
    part=task["part"]
    mod=module("asp_bridge")
    o=mod.KVCompressor(model,tok)
    _,groups=regress.plan()
    samples=[]
    for doc,g in groups.items():
        samples.append((doc,g[0]["task"],g[0]))
    random.Random(7777).shuffle(samples)
    for r in read(DATA/"dev/plan.json"):
        samples.append((r["id"],r["kind"],r))
    result=[]
    for key,kind,r in samples[part::task["parts"]]:
        if "doc" in r:
            x=torch.tensor([regress.token_bytes(r,True)],device="cuda")
            _,kv,q=prefill(model,x,32)
            info=dict(input_ids=x,context_length=r["cut"])
            scores=o.importance(kv,q,info)
            peak=mod.sample_future(o,kv,x)
            del kv,q
        else:
            x=ids(r)
            cache=torch.load(POOL/"results"/"replay"/(key+".pt"),map_location="cuda",weights_only=True)
            scores,peak=cache["scores"],cache["peaks"]
        v=spectrum(o,scores,peak,x.flatten())
        result.append(dict(id=key,kind=kind,n=x.numel(),spectrum=v))
        print(key,kind,x.numel())
    save(out/f"{part}.json",result)
    paths=[out/f"{i}.json" for i in range(task["parts"])]
    if all(p.is_file() for p in paths):
        groups=defaultdict(list)
        for f in paths:
            for r in read(f):
                groups[r["kind"]].append(r["spectrum"])
        save(out/"summary.json",{k:np.round(np.mean(v,0),5).tolist() for k,v in groups.items()})
