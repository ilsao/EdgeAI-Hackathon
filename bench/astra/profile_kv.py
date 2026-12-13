"""Development cache of replay signals computed from the prefix alone."""
import importlib.util
import time

import torch
from common import prefill
from config import DATA,FILES,read
from dispatch import POOL
from teacher import ids

def module(name):
    spec=importlib.util.spec_from_file_location(name,FILES/name/"compress.py")
    mod=importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod

@torch.inference_mode()
def run(task,model,tok):
    mod=module("v13_exact")
    o=mod.KVCompressor(model,tok)
    plan=read(DATA/"dev/plan.json")
    for r in plan[task["part"]::task["parts"]]:
        p=POOL/"results"/task["tag"]/(r["id"]+".pt")
        if p.exists():
            continue
        start=time.time()
        n=r["cut"]
        x=ids(r)
        _,kv,q=prefill(model,x,32)
        ready=mod.demand(kv,q,o.params["demand"])
        peaks=mod.sample_future(o,kv,x)
        scores=o.importance(kv,q,dict(input_ids=x,context_length=n))
        torch.save(dict(peaks=peaks.cpu(),scores=scores.cpu(),ready=ready),p)
        del scores,peaks,kv,q
        t=torch.load(POOL/"results/teacher"/(r["id"]+".pt"),weights_only=True)
        assert t['teacher'].isfinite().all() and 0<len(t['targets'])<=r['limit']
        print("replay",r["id"],n,round(ready,3),round(time.time()-start,3))
