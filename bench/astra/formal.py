"""Run encoder, model-free decoder and grader as separate invocations."""
import io
import os
import sys
import time
from pathlib import Path

import torch
from common import load_model,tokenizer
from config import DATA,FILES,read,save,sha
from continuation import complete_batched
from dispatch import POOL
from lbmetrics import score
from lbplan import MANIFEST,FOLDER
from metrics import per_answer,agreement
from profile_kv import module
from reference import greedy_decode,eos_token_ids,rotate_half,norm,scores
from teacher import ids
from upstream import prefill

def clock():
    torch.cuda.synchronize()
    return time.perf_counter()

def clean(model):
    assert all(not (m._forward_hooks or m._forward_pre_hooks) for m in model.modules())
    return [w._version for w in model.parameters()]

def verify(layers,n):
    assert len(layers)==36
    checks=[]
    for k,v,m in layers:
        assert k.shape==v.shape and k.ndim==4 and k.shape[:2]==(1,8) and k.size(3)==128
        assert 1<=k.size(2)<=n and k.dtype==v.dtype==torch.bfloat16
        assert m.shape==k.shape[:3] and m.dtype==torch.bool
        checks.extend((k.isfinite().all(),v.isfinite().all(),m.any(-1).all()))
    assert torch.stack(checks).all()
    return int(torch.stack([m.long().sum() for k,v,m in layers]).sum())

def locked(names):
    result={}
    for name in names:
        assert name.isidentifier()
        directory=FILES/name
        assert (directory/"compress.py").stat().st_size<=2**20
        assert (directory/"assets.pt").stat().st_size<=100*2**20
        result[name]={f:sha(directory/f) for f in ("compress.py","assets.pt")}
        if name=="v13_r180":
            assert result[name]==read(MANIFEST.parents[1]/"v13_r180.json")
    return result

task=read(Path(sys.argv[1]))
phase=sys.argv[2]
if task.get("prompt"):
    from prompt import run_prompt
    run_prompt(task,phase)
    sys.exit()
if task.get("regress"):
    from regress import run_regress
    run_regress(task,phase)
    sys.exit()
split=task["split"]
rank=task["part"]
names=task["names"]
out=POOL/"results"/task["tag"]
scratch=Path(os.environ["SCRATCH_EVAL"])/task["tag"]
scratch.mkdir(exist_ok=True)
manual=split in ("lb","lbdev")
assert task["parts"]==16
if split=="lb":
    dataset=FOLDER
    plan=MANIFEST
    rows=read(plan)["rows"]
else:
    assert split in ("dev","replication","blind","lbdev")
    dataset=POOL/"results"/split if manual else DATA/split
    plan=dataset/"plan.json"
    rows=read(plan)
    if not manual:
        assert sha(plan)==read(MANIFEST.parents[2]/"oj_proxy/results/manifest.json")["splits"][split]["sha"]
meta=dict(split=split,plan=sha(plan),source=sha(Path(__file__)),files=locked(names),part=rank,job=os.environ["SLURM_JOB_ID"],host=os.uname().nodename)
if split=="blind":
    assert read(Path(__file__).with_name("blind-lock.json"))==meta["files"]
rows=[r for r in rows if r["rank"]==rank]
if phase=="encode":
    save(scratch/"meta.json",meta)
else:
    assert read(scratch/"meta.json")==meta

def parse(r,key):
    return scratch/(r["id"]+key+".pt")

def encode(model,tok,objs,r,order,stamp):
    n=r["cut"]
    x=ids(r,True,dataset)
    torch.cuda.reset_peak_memory_stats()
    t=clock()
    kv,q,_=prefill(model,x,None,32)
    pre=clock()-t
    peak=torch.cuda.max_memory_allocated()
    raw=sum(t.nbytes for pair in kv for t in pair)
    assert raw==n*147456
    cost={}
    for name in order:
        torch.cuda.reset_peak_memory_stats()
        t=clock()
        blob=objs[name].compress(kv,q,dict(input_ids=x,context_length=n))
        a=clock()
        f=io.BytesIO()
        torch.save(blob,f)
        b=clock()
        size=f.tell()
        assert 0<size<=2*raw and clean(model)==stamp
        parse(r,name).write_bytes(f.getbuffer())
        cost[name]=dict(raw=raw,size=size,pre=pre,compress=a-t,dump=b-a,encode_peak=max(peak,torch.cuda.max_memory_allocated()))
        del f,blob
    return dict(cost=cost)

def decode(model,tok,objs,r,order,stamp):
    packet=read(scratch/(r["id"]+".json"))
    n=r["cut"]
    x=ids(r,False,dataset)
    suffix=x[0,n:].tolist()
    def greedy(cache):
        if not manual:
            return complete_batched(model,tok,cache,x,n,r["limit"])
        y=greedy_decode(model,tok,cache,n,max_new_tokens=r["limit"],eos_ids=eos_token_ids(model,tok),force_ids=suffix)
        return tok.decode(y,skip_special_tokens=True)
    texts={}
    if task.get("bf16",True):
        kv,q,_=prefill(model,x[:,:n],None,1)
        texts["matched"]=greedy([(k,v,None) for k,v in kv] if manual else kv)
        del kv,q
        if manual and task.get("full",True):
            kv,q,logits=prefill(model,x,None,1)
            y=greedy_decode(model,tok,[(k,v,None) for k,v in kv],x.size(1),first_token=int(logits.argmax()),max_new_tokens=r["limit"],eos_ids=eos_token_ids(model,tok))
            texts["full"]=tok.decode(y,skip_special_tokens=True)
            del kv,q
    for name in order:
        path=parse(r,name)
        cost=packet["cost"][name]
        assert path.stat().st_size==cost["size"]
        torch.cuda.reset_peak_memory_stats()
        t=clock()
        with path.open("rb") as f:
            blob=torch.load(f,map_location="cpu",weights_only=True)
        a=clock()
        layers=objs[name].decompress(blob)
        b=clock()
        visible=verify(layers,n)
        calls=0
        boundary=None
        def step(m,args,out):
            nonlocal calls,boundary
            calls+=1
            if manual and calls==len(suffix):
                boundary=clock()
        with model.lm_head.register_forward_hook(step):
            t1=clock()
            texts[name]=greedy(layers)
            t2=clock()
        if manual:
            assert boundary is not None
            cost.update(question_seconds=boundary-t1,continuation_seconds=t2-boundary,
                        forced_tokens=len(suffix),additional_steps=calls-len(suffix))
        cost.update(load=a-t,restore=b-a,decode=t2-t1,decode_peak=torch.cuda.max_memory_allocated(),visible=visible)
        assert clean(model)==stamp
        del layers,blob
    return dict(**packet,texts=texts)

def grade():
    result=[]
    for r in rows:
        path=dataset/(r["id"]+".refs")
        assert sha(path)==r["refs"]
        refs=read(path)
        item=read(scratch/(r["id"]+".json"))
        texts=item.pop("texts")
        versions={}
        for name,txt in texts.items():
            if manual:
                v={**scores(txt,refs["answers"]),"lb":float(score(r["task"],txt,refs["answers"],refs["classes"]))}
            else:
                v=per_answer(txt,refs)
            if "matched" in texts:
                v["agreement"]=agreement(txt,texts["matched"])
            versions[name]=v
        result.append(dict(id=r["id"],kind=r.get("kind",r.get("task")),cut=r["cut"],scores=versions,**item))
    save(out/f"{rank}.json",dict(**meta,rows=result))
    print("grade",task["tag"],len(result))

def run():
    torch.cuda.set_per_process_memory_fraction(min(1.,30*2**30/torch.cuda.get_device_properties(0).total_memory))
    model,tok=load_model(),tokenizer()
    stamp=clean(model)
    objs={name:module(name).KVCompressor(model if phase=="encode" else None,tok) for name in names}
    assert clean(model)==stamp and all(o.query_window==32 and not hasattr(o,"observe_prefill") for o in objs.values())
    for j,r in enumerate(rows):
        k=(j+rank)%len(names)
        start=clock()
        with torch.inference_mode():
            data=(encode if phase=="encode" else decode)(model,tok,objs,r,names[k:]+names[:k],stamp)
        save(scratch/(r["id"]+".json"),data)
        print(task["tag"],phase,j+1,len(rows),r.get("task",r.get("kind")),round(clock()-start,3))
if phase=="grade":
    grade()
else:
    run()
