"""Contextual decoder calibration. Only synthetic, standard library and RACE train text."""
import math
import os
import random
import sys
import sysconfig
import time
from pathlib import Path

import torch
from common import load_model,tokenizer,prefill
from config import BENCH
from dispatch import POOL
from profile_kv import module

def sentences(tok,i,seed,style):
    from synthetic import name,key
    rng=random.Random(seed+713*i)
    tags=rng.sample(range(100000,999999),480)
    header=tok.apply_chat_template([dict(role="user",content="CONTENT")],tokenize=False,add_generation_prompt=True,enable_thinking=False).split("CONTENT")[0]
    rows=[]
    for j in range(480):
        if style==0:
            rows.append(f"On route {name(rng)} the driver is {name(rng)}. Vehicle number {tags[j]} is scheduled at {rng.randrange(10,21)}:00. Packages due for delivery: {rng.randrange(240,975)}.")
        elif style==1:
            rows.append(f"{key(rng,3)}{tags[j]} | {key(rng,6)} | {rng.randrange(1,28)} Aug | {name(rng)} | {name(rng)}")
        else:
            rows.append(f"第 {j+1} 筆：{name(rng)} 公司於三月 {rng.randrange(1,28)} 日在 {name(rng)} 收到編號 {tags[j]} 的訂單，數量為 {rng.randrange(1,9860)} 件。")
    return tok.encode(header+"\n".join(rows),add_special_tokens=False)[:rng.randint(6144,14700)]

def calibration(tok,part,seed):
    sys.path.insert(0,str(BENCH/"response175"))
    from training import examples
    from __main__ import samples
    race=examples(tok,part,6,seed+11)
    for _ in range(6):
        x,_=next(race)
        yield "race",x
    for j in range(5):
        x,_=samples(tok,(j*16+part)*7+131,seed)
        yield "generated",x
    rng=random.Random(seed+part)
    files=sorted(f for f in Path(sysconfig.get_path("stdlib")).rglob("*.py") if "site-packages" not in f.parts and f.stat().st_size>24000)
    text="\n".join(p.read_text(errors="replace") for p in rng.sample(files,4))
    yield "code",tok.encode(text,add_special_tokens=False)[:rng.randint(5000,13500)]
    for j in range(4):
        yield "table",sentences(tok,j*16+part,seed,(part+j)%3)

@torch.inference_mode()
def collect(mod,o,model,seq,m):
    x=torch.tensor([seq],device="cuda")
    n=len(seq)
    _,kv,q=prefill(model,x,32)
    rec=o.importance(kv,q,dict(input_ids=x,context_length=n))
    o.importance=lambda *_:rec
    try:
        packet=o.encode_packet(kv,q,dict(input_ids=x,context_length=n),False)
    finally:
        del o.importance
    decoded=o.decompress(packet)
    payload=o.inner_packet(packet[0])
    side=payload[0][0][1]
    mask=mod.coded_mask(payload)
    z=mod.normalized(o,side)
    ix=torch.randperm(n-16,device="cuda")[:m]+8
    assert len(ix)==m
    score=rec[:,:,ix].clamp_min(1.e-9)/rec[:,:,4:-4].mean(-1,True).clamp_min(1e-8)
    code=torch.stack([z[ix+j] for j in [0,-1,-2,1]]+[sum(z[ix-j] for j in range(3,9))/6],dim=1)
    errors=[]
    for i,((k,v),(a,b,_)) in enumerate(zip(kv,decoded)):
        dk=mod.rotary(k[0,:,ix].float()-a[0,:,ix].float(),ix,True)
        dv=v[0,:,ix].float()-b[0,:,ix].float()
        u=(torch.cat((dk,dv))@o.params["basis"][i].float())/o.params["rms"][i,:,None]
        errors.append(u.permute(1,0,2).bfloat16())
    error=torch.stack(errors,dim=1)
    assert error.isfinite().all()
    return dict(n=n,code=code.half().cpu(),mask=mask[:,:,ix].permute(2,0,1).contiguous().cpu(),score=score.clamp_max(2048).half().permute(2,0,1).contiguous().cpu(),error=error.contiguous().cpu())

def main(task):
    part=task["part"]
    torch.manual_seed(27192751+part)
    torch.cuda.set_per_process_memory_fraction(min(1.,31*2**30/torch.cuda.get_device_properties(0).total_memory))
    model=load_model()
    tok=tokenizer()
    mod=module("asp_nonlocal")
    obj=mod.KVCompressor(model,tok)
    out=POOL/"results"/task["tag"]
    for j,(source,seq) in enumerate(calibration(tok,part,task.get("seed",581107))):
        path=out/f"{part}_{j}.pt"
        if path.exists():continue
        t=time.time()
        data=collect(mod,obj,model,seq,task.get("samples",1024))
        torch.save(dict(source=source,**data),path)
        print("collected",part,j,source,len(seq),round(time.time()-t,2),round(torch.cuda.max_memory_allocated()/2**30,2))
