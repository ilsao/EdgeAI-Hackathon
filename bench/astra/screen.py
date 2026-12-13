"""Single-process development only. Evaluation inputs are never shared with codecs."""
import io
import random
import time
import torch
from common import prefill
from config import DATA,FILES,read,save,sha
from continuation import complete_batched
from dispatch import POOL
from metrics import per_answer
from profile_kv import module
from teacher import ids,forced

def clock():
    torch.cuda.synchronize()
    return time.time()

def score(model,tok,layers,r,generate):
    n=r["cut"]
    x=ids(r,False)
    t=torch.load(POOL/"results/teacher"/(r["id"]+".pt"),weights_only=True,map_location="cuda")
    targets,teacher=t["targets"],t["teacher"]
    masked=any(len(item)>2 and not bool(item[2].all()) for item in layers)
    result={}
    if masked:
        from sparse.masked import forced as masked_forced
        pred=masked_forced(model,layers,x[0,n:],targets,n)
    else:
        pred=forced(model,layers,x[0,n:],targets,n)
    if pred is not None:
        diff=teacher-pred
        kl=(teacher.exp()*diff).sum(-1)
        result.update(n=len(targets),top=int((teacher.argmax(1)==pred.argmax(1)).sum()),kl=float(kl.sum()),kl0=float(kl[0]),top0=int(teacher[0].argmax()==pred[0].argmax()),dnll=float(diff.gather(1,targets[:,None]).sum()))
    if generate:
        answer=complete_batched(model,tok,layers,x,n,r["limit"])
        refs=read(DATA/"dev"/(r["id"]+".refs"))
        base=tok.decode(targets.tolist(),skip_special_tokens=True)
        result.update(per_answer(answer,refs),agree=int(base==answer),bf16=per_answer(base,refs))
    return result

def get_objects(task,model,tok):
    objs={}
    for name in task['variants']:
        mod=module(name)
        obj=mod.KVCompressor(model,tok)
        assert obj.query_window==32
        objs[name]=mod,obj,sha(FILES/name/"compress.py")
    return objs

def set_options(obj,options):
    old={}
    for k,v in options.items():
        assert not k.startswith("_") and isinstance(getattr(obj,k),(int,float,tuple,bool,str))
        old[k]=getattr(obj,k)
        setattr(obj,k,v)
    return old

@torch.inference_mode()
def run(task,model,tok):
    plan=read(DATA/"dev/plan.json")
    random.Random(task.get("seed",41845)).shuffle(plan)
    if task.get("kinds"):
        plan=[r for r in plan if r["kind"] in task["kinds"]]
    plan=plan[task.get("start",0):task.get("stop",len(plan))]
    out=POOL/"results"/task["tag"]
    cached=task.get("cached",False)
    objs=get_objects(task,model,tok)
    for r in plan[task["part"]::task["parts"]]:
        dest=out/(r["id"]+".json")
        if dest.exists():
            continue
        n=r["cut"]
        x=ids(r)
        start=clock()
        _,kv,q=prefill(model,x,32)
        info=dict(input_ids=x,context_length=n)
        if cached:
            data=torch.load(POOL/"results/replay"/(r["id"]+".pt"),weights_only=True,map_location="cuda")
        result={}
        refkv=None
        for name,(mod,obj,digest) in objs.items():
            if cached:
                obj.importance=lambda *_:data["scores"]
                mod.sample_future=lambda *_:data["peaks"]
            if task.get("share_preparation"):
                prepared=type(obj).prepare(obj,kv,q,info)
                obj.prepare=lambda *_:prepared
            for label,opts in task['variants'][name].items():
                old=set_options(obj,opts)
                torch.cuda.reset_peak_memory_stats()
                t=clock()
                if task.get("fast",False):
                    packet=obj.encode_packet(kv,q,info,False)
                else:
                    packet=obj.compress(kv,q,info)
                f=io.BytesIO()
                torch.save(packet,f)
                size=f.tell()
                a=clock()
                layers=obj.decompress(packet)
                b=clock()
                del packet
                result[label]=dict(source=digest,raw=147456*n,size=size,enc=a-t,dec=b-a,peak=torch.cuda.max_memory_allocated(),**score(model,tok,layers,r,task.get("generate",True)))
                if task.get("compare"):
                    if refkv is None:
                        refkv=[[x.cpu() for x in row] for row in layers]
                    else:
                        result[label]["identical"]=all(torch.equal(a.cpu().view(torch.uint8),b.view(torch.uint8)) for row,ref in zip(layers,refkv,strict=True) for a,b in zip(row,ref,strict=True))
                del layers
                set_options(obj,old)
            if task.get("share_preparation"):
                del obj.prepare,prepared
        save(dest,dict(id=r["id"],kind=r["kind"],length=n,bin=r["bin"],results=result))
        print("dev",r["id"],r["kind"],n,round(clock()-start,2),[(k,round(v["raw"]/v["size"],1),v.get("exact"),round(v.get("kl",0),2)) for k,v in result.items()])
        del kv,q
    from finish import complete
    complete(task,model,tok)
