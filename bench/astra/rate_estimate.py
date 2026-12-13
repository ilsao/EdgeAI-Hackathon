"""Estimate PQ byte demand from unlabeled prefix features, before encoding."""
import json
import numpy as np
from config import BENCH,DATA,read,save
from dispatch import POOL
import regress
from profile_kv import module
from distribution import describe
from collections import defaultdict

def run(task,model,tok):
    obj=module("asp_voyage").KVCompressor(model,tok)
    cls=obj.tclass.numpy()
    rows=read(BENCH/"v13/results/lb-plan.json")["rows"]
    inputs=[(r["task"],np.fromfile(DATA/"dx-lb"/(r["id"]+".ids"),dtype="<u4",count=r["cut"])) for r in rows]
    inputs.extend((g[0]["task"],np.array(regress.token_bytes(g[0],True))) for g in regress.plan()[1].values())
    assert len(inputs)==369
    a=defaultdict(list)
    for tag,x in inputs:
        a[tag].append(describe(x,cls))
        a["all"].append(a[tag][-1])
    result={}
    for k,items in a.items():
        digit,_,mono,pair,_,seq,_,n=np.array(items).T
        def unit(x):
            return x.clip(0,1)
        template=unit((pair-.37)/.32)
        redundant=unit((seq-.045)/.25)
        numeric=unit((digit-.34)/.10)*unit((.99-pair)/.06)
        prose=unit(2.-digit/.009)*(1.-unit((pair-.37)/.18))
        varied=unit((1.-mono-.16)/.08)
        free=varied*(1-template)*(1-redundant)
        generic=(1-varied)*(1-template)*(1-redundant)
        w=np.stack([(1-numeric)*prose,numeric,(1-numeric)*(1-prose)*free,
                    (1-numeric)*(1-prose)*generic,(1-numeric)*(1-prose)*(1-free-generic)])
        assert np.allclose(w.sum(0),1)
        result[k]=dict(n=int(n.sum()),factors=np.average(w,axis=1,weights=n).round(5).tolist())
    save(POOL/"results"/task["tag"]/"summary.json",result)
