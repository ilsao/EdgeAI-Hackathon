"""Distill channel and token gains on independent contexts at the target rate."""
import json
import random
import sys
import time
from pathlib import Path

import torch
from transformers import DynamicCache
from build import HERE,SUB,swap,materialize
from common import prefill,load_model,tokenizer
from config import save,read,sha
from dispatch import POOL
from profile_kv import module

SCALE=.16
def dynamic_affine(j,x,coef,kept,popularity):
    y=x[0,:,4:-4]
    st=y.float().square().mean(1,True).clamp_min(1.e-10).sqrt()
    a,b,c,d,e,f=coef[j].unbind(0)
    # Interpolate channel-wise corrections by the availability of a PQ
    # refinement and the density of other heads also refined at this token.
    g=kept[:,:,None]
    offset=a[:,None]+g*b[:,None]+popularity*c[:,None]
    factor=d[:,None]+g*e[:,None]+popularity*f[:,None]
    v=y+(offset*st+factor*y).bfloat16()
    return torch.cat([x[:,:,:4],v[None],x[:,:,-4:]],2)

def corrected(layers,mask,params):
    density=mask[:,:,4:-4].float().sum((0,1))
    density=((density-density.mean())/density.std().clamp_min(2)).clamp(-2,2)[None,:,None]
    output=[]
    for i,row in enumerate(layers):
        m=mask[i,:,4:-4].float()
        output.append(tuple(dynamic_affine(j,x,params[i],m,density) for j,x in enumerate(row[:2])))
    return output

def response(model,layers,prompt,targets):
    seq=torch.cat([prompt,targets[:-1]])[None]
    n=layers[0][0].size(2)
    pos=torch.arange(n,n+seq.size(1),device=seq.device)
    obj=model(input_ids=seq,past_key_values=DynamicCache.from_legacy_cache(layers),
              cache_position=pos,position_ids=pos[None],use_cache=True,
              logits_to_keep=len(targets),output_hidden_states=True)
    h=torch.stack(obj.hidden_states[6::6])[:,0]
    return obj.logits[0].float(),torch.nn.functional.normalize(h.float(),dim=-1)

@torch.no_grad()
def calibration(task,model,tok):
    sys.path.insert(0,str(HERE.parent/"response175"))
    from training import examples
    from __main__ import samples,answer
    tag=task["name"]
    part=task["part"]
    seed=task.get("seed",733822)
    mod=module(tag)
    obj=mod.KVCompressor(model,tok)
    nprose=task.get("prose",6)
    nsynth=task.get("synthetic",3)
    data=[]
    for i in range(nsynth):
        data.append(samples(tok,(part+i*16)*23+5,seed))
    data.extend(list(examples(tok,part,nprose,seed+5)))
    if task.get("narrative"):
        from narrative_fit import articles
        stories=list(articles(tok,part,seed))
        if "narrative_n" in task:
            random.Random(part+seed).shuffle(stories)
            stories=stories[:task["narrative_n"]]
        data.extend(stories)
    result=[]
    for i,(doc,tasks) in enumerate(data):
        start=time.time()
        n=len(doc)
        ids=torch.tensor([doc],device="cuda")
        _,kv,q=prefill(model,ids,32)
        for attr,v in task["coeff"][i%len(task["coeff"])].items():
            assert hasattr(obj,attr)
            setattr(obj,attr,v)
        info=dict(input_ids=ids,context_length=n)
        packet=obj.encode_packet(kv,q,info,False)
        cache=obj.decompress(packet)
        layers=[(k.clone(),v.clone()) for k,v,_ in cache]
        mask=mod.coded_mask(packet[0]).clone()
        if task.get("context_train"):
            mask=(mask,mod.normalized(obj,packet[0][0][0][1]).clone())
        del packet,cache
        goals=[]
        for j,s in enumerate(tasks[:task.get("questions",6)]):
            suffix,targets=answer(model,kv,n,s,length=(3 if i>=nsynth and j<3 else 8))
            logit,state=response(model,kv,suffix,targets)
            goals.append((suffix,targets,logit.bfloat16(),state.bfloat16()))
        result.append((layers,mask,goals))
        del kv,q
        print("data",part,i,n,len(goals),round(time.time()-start,1),round(torch.cuda.max_memory_allocated()/2**30,1))
    return result

def train(task):
    torch.cuda.set_per_process_memory_fraction(min(1.,58*2**30/torch.cuda.get_device_properties(0).total_memory))
    part=task["part"]
    torch.manual_seed(54336+part)
    rng=random.Random(9854634+part)
    root=POOL/"results"
    out=root/task["tag"]
    model,tok=load_model().requires_grad_(False),tokenizer()
    data=calibration(task,model,tok)
    torch.cuda.empty_cache()
    theta=torch.zeros(36,2,6,8,128,device="cuda",requires_grad=True)
    if task.get("warm"):
        theta.data.copy_(torch.load(root/task["warm"]/"mean.pt",map_location="cuda",weights_only=True))
    lr=task.get("lr",.018)
    optim=torch.optim.AdamW([theta],lr=lr,betas=(.85,.987),weight_decay=.02,fused=True)
    epochs=task.get("epochs",4)
    order=[(i,j) for i,(_,_,s) in enumerate(data) for j in range(len(s))]
    history=[]
    scales=theta.new_tensor([1.,1.,.6,.75,.75,.5])[None,None,:,None,None]
    for epoch in range(epochs):
        start=time.time()
        rng.shuffle(order)
        stats=[]
        for i,j in order:
            layers,mask,goals=data[i]
            suffix,targets,teacher,hidden=goals[j]
            optim.zero_grad(set_to_none=True)
            coeff=SCALE*theta.tanh()*scales
            cache=corrected(layers,mask,coeff)
            pred,h=response(model,cache,suffix,targets)
            t=task.get("temperature",1.7)
            p=(teacher.float()/t).log_softmax(-1)
            kl=(p.exp()*(p-(pred/t).log_softmax(-1))).sum(1).clamp_min(0)*t**2
            err=(h-hidden.float()).square().sum(-1)
            loss=.35*(kl+.04).log().mean()+.20*(kl[0]+.04).log()+.2*(err+.005).log().mean()+.25*(err[:,-len(targets):]+.005).log().mean()
            loss.backward()
            with torch.no_grad():
                g=theta.grad
                g.div_(g.norm().clamp_min(1e-8))
                g.add_(.00025*theta)
                optim.step()
                theta.clamp_(-2.5,2.5)
                stats.append([float(loss),float(kl.mean()),float(err.mean())])
            del cache,pred,h,loss
        assert theta.isfinite().all()
        print("epoch",part,epoch,torch.tensor(stats).mean(0).tolist(),float(theta.detach().std()),round(time.time()-start,1),round(torch.cuda.max_memory_allocated()/2**30,1))
        history.append(theta.detach().cpu().clone())
        torch.save(torch.stack(history),out/f"{part}.pt")

def apply(raw):
    import inspect
    raw=swap(raw,'        center = asset.pop("center")','''        self.dynamic=asset.pop("dynamic").float().cuda()
        center = asset.pop("center")''')
    raw=swap(raw,'    repeat_mix = 1.0','''    dynamic_gain=1.
    dynamic_k=1.
    dynamic_v=1.
    dynamic_role=1.
    dynamic_separate=1.
    repeat_mix = 1.0''')
    raw=swap(raw,'        return layers\n\n    @torch.inference_mode()\n    def repack(','''        if self.dynamic_gain:
            weight=self.dynamic.new_tensor([self.dynamic_k,self.dynamic_v])[None,:,None,None,None]
            strength=self.dynamic.new_tensor([1.,self.dynamic_separate,self.dynamic_role]*2)[None,None,:,None,None]
            params=self.dynamic*weight*strength*self.dynamic_gain
            raw=corrected(layers,coded_mask(payload),params)
            return [(k,v,mask) for (k,v),(_,_,mask) in zip(raw,layers)]
        return layers

    @torch.inference_mode()
    def repack(''')
    return raw+"\n"+inspect.getsource(dynamic_affine)+"\n"+inspect.getsource(corrected)

def merge(task):
    root=POOL/"results"/task["source"]
    rows=[]
    meta=[]
    spec=read(root/"run.json")
    for i in range(spec["parts"]):
        p=root/f"{i}.pt"
        theta=torch.load(p,weights_only=True)
        assert len(theta)==spec["epochs"] and torch.isfinite(theta).all()
        rows.append(theta)
        meta.append(sha(p))
    theta=torch.stack(rows).mean(0)[task.get("epoch",-1)]
    target=POOL/"results"/task["tag"]
    torch.save(theta,target/"mean.pt")
    gains=SCALE*theta.tanh()*theta.new_tensor([1.,1.,.6,.75,.75,.5])[None,None,:,None,None]
    print("trained scale",gains.std((0,1,3,4)))
    save(target/"source.json",dict(spec=spec,hashes=meta))
    for name,parent in task["merge"].items():
        asset=torch.load(SUB/parent/"assets.pt",weights_only=True,map_location="cpu")
        asset["dynamic"]=gains.half()
        path=target/(name+".pt")
        torch.save(asset,path)
        materialize(name,apply((SUB/parent/"compress.py").read_text()),path)

def main(task):
    return merge(task) if task.get("merge") else train(task)
