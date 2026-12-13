"""Exploratory LongBench comparisons on a disjoint development pool, SDPA only."""
import random
import torch
from common import prefill
from config import read,save
from continuation import complete_batched
from dispatch import POOL
from lbmetrics import score
from reference import scores
from screen import get_objects,set_options,clock
from teacher import ids

@torch.inference_mode()
def run(task,model,tok):
    if "choice_mode" in task:
        import importlib,choices
        result=importlib.reload(choices).run(task,model,tok)
        if task.get("choice_mode")=="screen":
            from finish import complete
            complete(task,model,tok)
        return result
    root=POOL/"results"/"lbdev"
    out=POOL/"results"/task["tag"]
    shared=POOL/"results"/"lb-replay"
    shared.mkdir(exist_ok=True)
    plan=[r for r in read(root/"plan.json") if r["task"] in task["tasks"]]
    random.Random(4415).shuffle(plan)
    objs=get_objects(task,model,tok)
    for r in plan[:task.get("stop",1000)][task["part"]::task["parts"]]:
        dest=out/(r["id"]+".json")
        if dest.exists():continue
        n=r["cut"]
        start=clock()
        refs=read(root/(r["id"]+".refs"))
        x=ids(r,False,root)
        prefix=x[:,:n].clone()
        _,kv,q=prefill(model,prefix,32)
        info=dict(input_ids=prefix,context_length=n)
        cap=min(r["limit"],task.get("cap",48))
        def grade(layers):
            text=complete_batched(model,tok,layers,x,n,cap)
            values=scores(text,refs["answers"])
            lb=score(r["task"],text,refs["answers"],refs["classes"])
            return dict(**values,lb=lb,text=text)
        replay=shared/(r["id"]+".pt")
        if not replay.exists():
            obj=next(iter(objs.values()))[1]
            peaks=type(obj).importance(obj,kv,q,info)
            temp=replay.with_suffix("."+task["tag"]+".tmp")
            torch.save(peaks.cpu(),temp)
            temp.replace(replay)
        peaks=torch.load(replay,weights_only=True,map_location="cuda")
        result={}
        if task.get("base",True):
            result["bf16"]=grade(kv)
        for name,(mod,obj,digest) in objs.items():
            if task.get("cached",True):
                obj.importance=lambda *_:peaks
            for label,opts in task["variants"][name].items():
                old=set_options(obj,opts)
                pkt=obj.compress(kv,q,info)
                layers=obj.decompress(pkt)
                result[label]=grade(layers)
                result[label]["source"]=digest
                result[label]["ratio"]=147456*n/mod.archive_size(pkt)
                del layers,pkt
                set_options(obj,old)
        save(dest,dict(id=r["id"],kind=r["task"],length=n,cap=cap,results=result))
        print("english",r["id"],r["task"],round(clock()-start,2),[round(v["lb"],3) for v in result.values()])
        del kv,q
    from finish import complete
    complete(task,model,tok)
