"""Independent hard K and V purchase decisions under a single byte constraint."""
import inspect,random,sys,time
from pathlib import Path
import torch
from bid_fit import sample,bid_features,bid_adjust,response,load_model,tokenizer,module,save,read,sha,SUB,POOL,materialize
def two_prices(prices,count,wk,wv):
    # Pair upgrade prices in units of bytes. Keep a buffer for selector bits.
    costs=prices.new_tensor([wk,wv])[:,None,None]
    target=count*15.
    with torch.no_grad():
        cut=prices.flatten().topk(int(2*count),sorted=False).values.amin()
        lower=cut-5.
        upper=cut+5.
        sizes=lambda c: ((prices>=c).sum((1,2))*costs[:,0,0]).sum()
        for _ in range(15):
            mid=(lower+upper)*.5
            ok=sizes(mid)<=target
            lower=torch.where(ok,lower,mid)
            upper=torch.where(ok,mid,upper)
        hard=(prices>=upper).float()
    return hard,upper,costs
def train(task):
    torch.cuda.set_per_process_memory_fraction(min(1.,98*2**30/torch.cuda.get_device_properties(0).total_memory))
    from __main__ import samples
    sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"response175"))
    from training import examples
    from narrative_fit import articles
    part=task["part"]
    seed=task.get("seed",74253)
    rng=random.Random(seed*13+part)
    model,tok=load_model().requires_grad_(False),tokenizer()
    mod=module(task["name"])
    obj=mod.KVCompressor(model,tok)
    obj.edge_q=15
    raw=[samples(tok,(part+j*16)*13,seed) for j in range(task.get("synthetic",2))]
    raw.extend(examples(tok,part,task.get("prose",4),seed))
    if task.get("story",3):
        extra=list(articles(tok,part,seed))
        rng.shuffle(extra)
        raw.extend(extra[:task.get("story",3)])
    data=[]
    for i,(doc,qs) in enumerate(raw):
        t=time.time()
        data.append(sample(model,tok,mod,obj,doc,qs,task))
        print("sample",part,i,len(doc),round(time.time()-t,2),round(torch.cuda.max_memory_allocated()/2**30,1))
    order=[(i,j) for i,item in enumerate(data) for j in range(len(item[-1]))]
    optdir=POOL/"results"/task["tag"]
    p=torch.zeros(2,288,data[0][1].size(-1)+1,device="cuda")
    if task.get("warm"):
        p.copy_(torch.load(POOL/"results"/task["warm"]/"mean.pt",weights_only=True,map_location="cuda"))
    p.requires_grad_()
    opt=torch.optim.AdamW([p],lr=task.get("lr",.031),betas=(.80,.992),weight_decay=.06,fused=True)
    snaps=[]
    for epoch in range(task.get("epochs",4)):
        t0=time.time()
        rng.shuffle(order)
        history=[]
        tau=max(.18,.48*.8**epoch)
        for i,j in order:
            rank,feat,low,high,goals=data[i]
            x,y,teacher,hidden=goals[j]
            n=rank.shape[1]
            opt.zero_grad(set_to_none=True)
            adj=torch.stack([bid_adjust(feat,q,1.,1.) for q in p])
            score=rank+adj
            with torch.no_grad():
                count=int((n*rng.choice(task.get("rates",[285,288,292,385,485]))-420000)/15)
                mask,threshold,cost=two_prices(score,count,8.6,6.4)
                smooth=((score-threshold)/tau).sigmoid()
                slope=smooth*(1-smooth)/tau
            delta=score-score.detach()
            correction=(cost*delta*slope).sum()/(cost*slope).sum().clamp_min(1e-8)
            gate=(mask+slope*(delta-correction)).view(2,36,8,n)
            layers=[]
            for l,(a,b) in enumerate(zip(low,high)):
                m=gate[:,l,:,:,None].bfloat16()
                layers.append(tuple(u+w*(v-u) for u,v,w in zip(a,b,m)))
            if task.get("correct",True):
                layers=mod.corrected(layers,mask.detach().mean(0).view(36,8,n),obj.dynamic)
            pred,h=response(model,layers,x,y)
            temp=task.get("temperature",1.6)
            prob=(teacher.float()/temp).log_softmax(-1)
            kl=(prob.exp()*(prob-(pred/temp).log_softmax(-1))).sum(1).clamp_min(0)*temp**2
            err=(h-hidden.float()).square().sum(-1)
            loss=.35*(kl+.04).log().mean()+.2*(kl[0]+.04).log()+.2*(err+.005).log().mean()+.25*(err[:,-len(y):]+.005).log().mean()
            loss.backward()
            with torch.no_grad():
                g=p.grad
                g.div_(g.norm().clamp_min(1e-7))
                g.add_(.003*p)
                opt.step()
                p[:,:,0]-=p[:,:,0].mean()
                p.clamp_(-2.5,2.5)
                history.append([float(loss),float(kl.mean()),float(err.mean()),float(adj.std())])
            del layers,gate,adj,pred,h,loss
        assert p.isfinite().all()
        snaps.append(p.detach().cpu().clone())
        torch.save(torch.stack(snaps),optdir/f"{part}.pt")
        print("epoch",part,epoch,torch.tensor(history).mean(0).tolist(),round(time.time()-t0,1),round(torch.cuda.max_memory_allocated()/2**30,1))

def merge(task):
    src=POOL/"results"/task["source"]
    dest=POOL/"results"/task["tag"]
    spec=read(src/"run.json")
    files=[src/f"{i}.pt" for i in range(spec["parts"])]
    records=torch.stack([torch.load(p,weights_only=True) for p in files])
    assert records.shape[:2]==(spec["parts"],spec["epochs"]) and records.isfinite().all()
    mean=records.mean(0)[-1]
    from duet_build import program
    print("K,V",mean.mean(1).tolist(),mean.std(1).tolist())
    torch.save(mean,dest/"mean.pt")
    save(dest/"source.json",dict(spec=spec,hashes=[sha(p) for p in files]))
    for name,parent in task["merge"].items():
        asset=torch.load(SUB/parent/"assets.pt",weights_only=True,map_location="cpu")
        asset["duet"]=mean.half()
        path=dest/(name+".pt")
        torch.save(asset,path)
        materialize(name,program((SUB/parent/"compress.py").read_text()),path)

def main(task):
    return merge(task) if "merge" in task else train(task)
