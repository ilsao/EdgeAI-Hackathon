"""Learn a global shadow price and per-head gains on synthetic calibration prompts."""
import os
import random
import sys
import time
import zlib
from pathlib import Path
import torch
from common import prefill,load_model,tokenizer
from config import read
from dispatch import POOL
from profile_kv import module
from teacher import forced
from transformers import DynamicCache

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"transfer"))
import synthetic
import prose

def samples(tok,i,seed):
    os.environ["PROSE_JOB"]="1017007"
    source=synthetic if i%3 else prose
    ids,tasks=source.make(tok,i,seed)
    tail=tok.apply_chat_template([{"role":"user","content":"BODY"}],tokenize=False,enable_thinking=False,add_generation_prompt=True).split("BODY")[1]
    rng=random.Random(773+i+seed)
    start=rng.randrange(32,len(ids)-96)
    prompt=tok.encode("\n\nWhich words immediately follow this phrase? Reproduce them exactly.\n",add_special_tokens=False)+ids[start:start+19]+tok.encode(tail,add_special_tokens=False)
    general=tok.encode("\n\nWrite a short summary mentioning specific details from this document."+tail,add_special_tokens=False)
    return ids,[p for p,_ in tasks]+[prompt,general]

def answer(model,kv,n,prompt,length=10):
    prompt=torch.tensor(prompt,device="cuda")
    cache=DynamicCache.from_legacy_cache(kv)
    result=[]
    tok=prompt
    for j in range(length):
        pos=torch.arange(n,n+tok.numel(),device="cuda")
        y=model(input_ids=tok[None],cache_position=pos,position_ids=pos[None],past_key_values=cache,use_cache=True,logits_to_keep=1)
        tok=y.logits[0,-1].argmax().view(1)
        result.append(tok)
        cache=y.past_key_values
        n+=pos.numel()
        if int(tok) in torch.as_tensor(model.generation_config.eos_token_id).flatten().tolist():
            break
    return prompt,torch.cat(result)

@torch.no_grad()
def prepared(model,tok,mod,o,i,seed):
    start=time.time()
    seq,tasks=samples(tok,i,seed)
    n=len(seq)
    ids=torch.tensor([seq],device="cuda")
    _,kv,q=prefill(model,ids,32)
    probes=[]
    for text in tasks:
        suffix,targets=answer(model,kv,n,text)
        t=forced(model,kv,suffix,targets,n)
        probes.append((suffix,targets,t))
    scores,side,res=o.prepare(kv,q,dict(input_ids=ids,context_length=n))
    pos=torch.arange(n,device="cuda")
    rank=o.select(scores,0.5)
    cls=o.tclass[ids.flatten().cpu()].cuda()
    for l,(k,v) in enumerate(res):
        x=torch.cat((mod.rotary(k[0],pos,True),v[0].float()))-o.params["mean"][l,:,None].float()
        err=(x@o.params["basis"][l].float()).norm(dim=-1)
        z=err/err[:,4:-4].mean(-1,True).clamp_min(1e-6)
        rank[l]*=z.view(2,8,n).mean(0).clamp(.25,4.).pow(.35)
    rank*=1.+(cls>0).float()
    rank[:,:,:4]=rank[:,:,-4:]=-1
    rank=rank.clamp_min(1e-12).log()
    rank[:,:,:4]=rank[:,:,-4:]=-100.
    def reconstruct(count):
        counts,edge,step,mask,kc,vc,kg,vg=o.pack(res,rank,count)
        def shrink(g):
            return (10*(g.float()/88).log2()).round().clamp(0,15).byte()
        gains=16*shrink(kg)+shrink(vg)
        packed=torch.frombuffer(bytearray(zlib.compress(gains.numpy(),1)),dtype=torch.uint8)
        core=((counts,edge,step,mask,kc,vc,packed),side)
        layers=o.decode(((*core[0][:-1],gains),side))
        for (_,v),(kh,vh,_) in zip(kv,layers):
            y=vh[0,:,4:-4]
            with torch.inference_mode():
                y.copy_((y.float()+.5*(v[0,:,4:-4].float().mean(1,True)-y.float().mean(1,True))).bfloat16())
        return [(k.clone(),v.clone()) for k,v,_ in o.affine(layers)]
    low=reconstruct(1)
    high=reconstruct((n-8)*288)
    print("prepared",i,n,round(time.time()-start,2),torch.cuda.max_memory_allocated()/2**30)
    return n,rank.clone(),low,high,probes

def learn(model,dataset,tag,i,epochs,seed):
    theta=torch.zeros(5,36,8,device="cuda",requires_grad=True)
    opt=torch.optim.Adam([theta],lr=.057,betas=(.82,.985))
    rng=random.Random(99311+seed+i)
    order=[(d,p) for d,s in enumerate(dataset) for p in range(len(s[-1]))]
    snapshots=[]
    for epoch in range(epochs):
        rng.shuffle(order)
        losses=[]
        tau=max(.11,.42*.74**epoch)
        for d,p in order:
            n,rank,low,high,probes=dataset[d]
            suffix,targets,t=probes[p]
            opt.zero_grad(set_to_none=True)
            rates=theta[0,:,:,None]+rank
            count=int((rng.uniform(275,340)*n-500000)/15)
            with torch.no_grad():
                threshold=rates.flatten().topk(count).values[-1]
                hard=(rates>=threshold).float()
                prob=((rates-threshold)/tau).sigmoid()
                der=prob*(1-prob)/tau
                norm=der.sum(-1)/der.sum().clamp_min(1.e-7)
            shift=((theta[0]-theta[0].detach())*norm).sum()
            mask=hard+(rates-rates.detach()-shift)*der
            scale=(.12*theta[1:].tanh()).exp()
            cache=[]
            for l,(a,b) in enumerate(zip(low,high)):
                new=[]
                m=mask[l,:,4:-4,None].bfloat16()
                for j,(x,y) in enumerate(zip(a,b)):
                    lo=x[0,:,4:-4]*scale[j,l,:,None,None].bfloat16()
                    hi=y[0,:,4:-4]*scale[j+2,l,:,None,None].bfloat16()
                    z=lo+m*(hi-lo)
                    new.append(torch.cat((x[:,:,:4],z[None],x[:,:,-4:]),dim=2))
                cache.append(tuple(new))
            trial=forced(model,cache,suffix,targets,n)
            kl=(t.exp()*(t-trial)).sum(-1)
            loss=.72*kl.mean()+.28*kl[0]
            loss.backward()
            with torch.no_grad():
                g=theta.grad
                assert torch.isfinite(g).all()
                g/=g.norm().clamp_min(1e-7)
                g.add_(.003*theta)
                opt.step()
                theta[0]-=theta[0].mean()
                theta.clamp_(-3,3)
                losses.append(float(loss))
            del cache
        snapshots.append(theta.detach().cpu().clone())
        torch.save(torch.stack(snapshots),POOL/"results"/tag/f"{i}.pt")
        print("epoch",epoch,round(sum(losses)/len(losses),4),theta.detach().std((1,2)).tolist(),round(torch.cuda.max_memory_allocated()/2**30,1))

def main():
    task=read(Path(sys.argv[1]))
    if task.get("batch30"):
        import batch30
        return batch30.main(task)
    if task.get("legacy"):
        import legacy
        return legacy.main(task)
    if task.get("external"):
        import subprocess
        for phase in ("encode","decode","grade"):
            subprocess.run([sys.executable,"-u",str(Path(__file__).with_name("external.py")),sys.argv[1],phase],check=True)
        return
    if task.get("graph_test"):
        import graph_test
        return graph_test.main(task)
    if task.get("context_train"):
        from context_fit import main as context
        return context(task)
    if task.get("duet_train"):
        from duet_fit import main as duet
        return duet(task)
    if task.get("bid_train"):
        from bid_fit import main as bid
        return bid(task)
    if task.get("dynamic"):
        from dynamic_fit import main as dynamic
        return dynamic(task)
    if task.get("innovation"):
        from innovation import main as innovate
        return innovate(task)
    if task.get("ctx_data"):
        from ctx_data import main as collect_data
        return collect_data(task)
    if task.get("ctx_fit"):
        from ctx_fit import main as fit_ctx
        return fit_ctx(task)
    if task.get("kvpred_fit"):
        from kvpred_fit import main as fit_kvpred
        return fit_kvpred(task)
    if task.get("coarse"):
        from coarse import main as fit_coarse
        return fit_coarse(task)
    if task.get("digit_fit"):
        from digit_fit import main as fit_digits
        return fit_digits(task)
    if "restore" in task:
        task.update(part=task["restore"],parts=16,tag="learn3")
    seed=task.get("seed",7257331)
    part=task["part"]
    if task.get("reuse"):
        old=POOL/"results"/task["reuse"]/f"{part}.pt"
        if old.is_file() and len(torch.load(old,weights_only=True))==task["epochs"]:
            (POOL/"results"/task["tag"]/old.name).write_bytes(old.read_bytes())
            print("reuse",old)
            return
    torch.manual_seed(seed+part)
    model=load_model().requires_grad_(False)
    tok=tokenizer()
    mod=module("asp_base")
    o=mod.KVCompressor(model,tok)
    data=[prepared(model,tok,mod,o,part+j*task["parts"],seed) for j in range(task.get("docs",5))]
    learn(model,data,task["tag"],part,task.get("epochs",6),seed)

if __name__=="__main__":
    main()
