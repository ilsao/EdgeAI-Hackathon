"""Examine whether unlabelled prompt consistency can compare candidate packets."""
import random
import hashlib
import math
import json
from pathlib import Path
import torch
from transformers import DynamicCache
from config import read,save,DATA,sha
import choices
from common import prefill
from screen import set_options,get_objects,clock
from teacher import ids
from dispatch import POOL

def tutor_inputs(tok,ids,scores,count):
    n=ids.numel()
    tail=tok.apply_chat_template([{"role":"user","content":"TEXT"}],
        add_generation_prompt=True,enable_thinking=False,tokenize=False).split("TEXT")[1]
    def encode(s):
        return tok.encode(s,add_special_tokens=False)
    seq=ids.reshape(-1).tolist()
    suffix=encode(tail)
    tf=[]
    readouts=[]
    groups=[]
    offsets=[]
    freq=ids.flatten().bincount()[ids.flatten()].float().rsqrt()
    replay=scores/scores[:,:,4:-4].mean(2,True).clamp_min(1e-8)
    priority=((.25+freq)*(.25+replay.clamp(.1,30).mean((0,1)))).cpu()
    anchors=[]
    for j in range(count):
        a,b=32+(n-64)*j//count,32+(n-64)*(j+1)//count
        anchors.append(a+int(priority[a:b].argmax()))
    for j,anchor in enumerate(anchors):
        if j%3==0:
            s=encode("\n\nGive the exact words following this quote, with no explanation.\n")+seq[anchor-14:anchor]+suffix
            readouts.extend([len(tf)+len(s)-1,len(tf)+len(s)])
            s=s+seq[anchor:anchor+2]
        elif j%3==1:
            s=encode("\n\nWhat does the document say about ")+seq[anchor-2:anchor+2]+encode("? Cite one specific detail.")+suffix
            readouts.extend([len(tf)+len(s)-1,len(tf)+len(s)-len(suffix)-1])
        else:
            s=encode("\n\nWhich phrase follows this passage? Give just the letter.\n")+seq[anchor-12:anchor]
            alternatives=[anchors[(j+t*2)%count] for t in range(4)]
            for k,ch in enumerate("ABCD"):
                i=alternatives[(k+j)%4]
                s+=encode("\n"+ch+". ")+seq[i:i+5]
            s+=suffix
            readouts.extend([len(tf)+len(s)-1,len(tf)+len(s)-len(suffix)-1])
        groups+=[j]*len(s)
        offsets+=list(range(len(s)))
        tf+=s
    owners=ids.new_tensor(groups)
    allow=torch.nn.functional.pad((owners[:,None]==owners[None,:]).tril_(),(n,0),value=True)
    return ids.new_tensor([tf]),n+ids.new_tensor([offsets]),allow[None,None],ids.new_tensor(readouts)

def tutor_reply(model,kv,test):
    x,pos,allowed,readout=test
    obj=model(input_ids=x,position_ids=pos,past_key_values=DynamicCache.from_legacy_cache([pair[:2] for pair in kv]),
              use_cache=True,attention_mask={"full_attention":allowed},logits_to_keep=readout,output_hidden_states=True)
    logits=obj.logits[0].float().log_softmax(-1)
    hidden=torch.stack([s[0,readout] for s in obj.hidden_states[6::6]])
    return logits,torch.nn.functional.normalize(hidden.float(),dim=-1)

def discrepancies(before,after):
    t,h=before
    p,g=after
    kl=(t.exp()*(t-p)).sum(-1).clamp_min(0.)
    miss=(t.argmax(1)!=p.argmax(1)).float()
    a=(h-g).square().sum(-1)
    return torch.stack([(kl+.01).log(),miss,(a.mean(0)+.001).log(),kl],1).reshape(-1,3,2,4).mean(0).cpu().tolist()

@torch.inference_mode()
def run(task,model,tok):
    mode=task['mode']
    if mode=="report":
        return summarize(task["source"])
    race=mode=="race"
    tag=task["tag"]
    root=POOL/"results"/tag
    source=POOL/"results"/task["source"]
    objects=get_objects(task,model,tok)
    assert len(objects)==1
    name=next(iter(objects))
    mod,o,code=objects[name]
    if race:
        rows=choices.plan(task)
    else:
        rows=read(DATA/"dev/plan.json")
        random.Random(41845).shuffle(rows)
        rows=rows[:task["stop"]]
    for row in rows[task['part']::task['parts']]:
        key=f"race-{row['dev']:03d}" if race else row['id']
        dest=root/(key+'.json')
        if dest.exists():continue
        start=clock()
        if race:
            path=choices.DATA/f"prefix{row['dev']}.pt"
            prefix=torch.load(path,map_location="cpu",weights_only=True)[None].cuda()
            fp=read(source/(key+".json"))["fingerprint"]
            path=choices.CACHE/f"{row['dev']:03d}-{fp}.pt"
        else:
            prefix=ids(row)
            path=POOL/"results/replay"/(key+".pt")
        n=prefix.size(1)
        cache=torch.load(path,map_location="cuda",weights_only=True)
        _,kv,q=prefill(model,prefix,32)
        info=dict(input_ids=prefix,context_length=n)
        o.importance=lambda *_:cache["scores"].clone()
        mod.sample_future=lambda *_:cache["peaks"].clone()
        prepared=type(o).prepare(o,kv,q,info)
        o.prepare=lambda *_:prepared
        test=tutor_inputs(tok,prefix,cache["scores"],task.get("count",12))
        before=tutor_reply(model,kv,test)
        values={}
        for label,opts in task['variants'][name].items():
            old=set_options(o,opts)
            packet=o.encode_packet(kv,q,info,False)
            layers=o.decompress(packet)
            values[label]=discrepancies(before,tutor_reply(model,layers,test))
            set_options(o,old)
            del layers,packet
        save(dest,dict(id=key,code=code,length=n,choices=values,elapsed=clock()-start))
        del o.prepare,kv,q,prepared,cache,before
        print(key,n,round(clock()-start,2))
    from finish import complete
    m=root/"markers"
    m.mkdir(exist_ok=True)
    (m/str(task["part"])).touch()
    if all((m/str(i)).exists() for i in range(task["parts"])):
        summarize(tag)

def summarize(tag):
    import numpy as np
    root=POOL/"results"/tag
    spec=read(root/"run.json")
    source=POOL/"results"/spec["source"]
    race=spec["mode"]=="race"
    rows=[read(p) for p in sorted(root.glob('*.json')) if p.stem not in ('run','summary')]
    assert len(rows)==spec["stop"]
    names=list(rows[0]["choices"])
    teacher=np.array([[r["choices"][n] for n in names] for r in rows])
    risks=teacher.mean(2)
    x=risks[:,:,0,0]+risks[:,:,0,2]+.4*risks[:,:,1,2]
    indices={n:np.full(len(rows),i) for i,n in enumerate(names)}
    indices["kl"]=risks[:,:,0,0].argmin(1)
    indices["hidden"]=risks[:,:,:,2].mean(2).argmin(1)
    indices["joint"]=x.argmin(1)
    for j,label in enumerate(("quote","qa","choice")):
        indices[label]=(teacher[:,:,j,0,0]+teacher[:,:,j,0,2]).argmin(1)
    targets=[]
    for r in rows:
        a=read(source/(r["id"]+".json"))["results"]
        block=[]
        for n in names:
            y=a[n]
            assert y["source"]==r["code"]
            qs=y["questions"] if race else [y]
            block.append([sum(z["exact"] for z in qs),sum(z["kl"] for z in qs),y["raw"],y["size"]])
        targets.append(block)
    scores=np.array(targets)
    indices["upper"]=scores[:,:,0].argmax(1)
    out={}
    for key,i in indices.items():
        y=scores[np.arange(len(rows)),i]
        out[key]=dict(correct=int(y[:,0].sum()),kl=float(y[:,1].sum()),ratio=float(y[:,2].sum()/y[:,3].sum()),counts=np.bincount(i,minlength=len(names)).tolist())
    save(root/"summary.json",out)
    print(tag,out)
