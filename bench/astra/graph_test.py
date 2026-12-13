"""Compare bytes at the lm head and per-step latency on an English development prefix."""
from config import read,save,sha
from teacher import ids
from dispatch import POOL
from upstream import prefill
from reference import eos_token_ids,greedy_decode
from common import load_model,tokenizer
from profile_kv import module
import torch
import graph_manual
import time
from pathlib import Path

def clock():
    torch.cuda.synchronize()
    return time.perf_counter()

@torch.inference_mode()
def main(task):
    model,tok=load_model(),tokenizer()
    root=POOL/"results"/"lbdev"
    rows=sorted(read(root/"plan.json"),key=lambda r:r["cut"])
    r=rows[(len(rows)-1)*task["part"]//(task["parts"]-1)]
    x=ids(r,False,root)
    n=r["cut"]
    start=clock()
    graph_manual.prepare(model)
    stats=dict(id=r["id"],n=n,setup=clock()-start,test=sha(Path(__file__)),source=sha(Path(graph_manual.__file__)),cases=[])
    kv,q,_=prefill(model,x[:,:n],None,32)
    suffix=x[0,n:n+64].tolist()
    for name in ("bf16","asp_d250"):
        if name=="bf16":layers=[(k,v,None) for k,v in kv]
        else:
            o=module(name).KVCompressor(model,tok)
            packet=o.compress(kv,q,dict(input_ids=x[:,:n],context_length=n))
            layers=o.decompress(packet)
        args=dict(eos_ids=eos_token_ids(model,tok),max_new_tokens=48,force_ids=suffix)
        stats["cases"].append(dict(name=name,**graph_manual.check(model,tok,layers,n,**args)))
        case=stats["cases"][-1]
        for label,fun in [("eager",greedy_decode),("graph",graph_manual.greedy_decode)]:
            start=clock()
            fun(model,tok,layers,n,**args)
            case[label]=clock()-start
        print(case)
        del layers
    save(POOL/"results"/task["tag"]/f'{task["part"]}.json',stats)
