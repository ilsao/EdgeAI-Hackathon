"""Conditional allocation. Train with the encoder's global hard budget forward,
and the derivative of a sigmoid budget constraint backward. No labels."""
import inspect
from pathlib import Path
import sys
import time
import random
import zlib

import torch
from common import prefill,load_model,tokenizer
from build import SUB,swap,materialize
from dispatch import POOL
from profile_kv import module
from config import save,read,sha
from dynamic_fit import response

def bid_features(scores, rank, peaks, cls, groups, residuals):
    # A head gets a constant, replay and probe evidence, a local context,
    # two residual magnitudes and the support statistics of other heads.
    n=scores.shape[-1]
    def smooth(a):
        return torch.nn.functional.avg_pool1d(a.reshape(-1,1,n),5,1,2,
                            count_include_pad=False).reshape(a.shape)
    def standard(a):
        s,m=torch.std_mean(a[...,4:-4],dim=-1,keepdim=True)
        return ((a-m)/s.clamp_min(.03)).clamp(-3,3)
    def freq(g):
        return torch.bincount(g,minlength=n).float()[g].log()
    r=standard(scores.clamp_min(1e-9).log())
    f=standard(peaks.clamp_min(1e-9).log())
    pr=standard(rank.clamp_min(1e-11).log())
    key,value=residuals.unbind(1)
    high=(pr>1.).float().mean((0,1))
    normal=pr.mean((0,1))
    prev=normal.roll(1)
    nxt=normal.roll(-1)
    tag=(cls!=0).float()
    joint=standard(freq(groups[1]))
    unigram=standard(freq(groups[0]))
    local=[
        .24*r, .20*smooth(r), .14*pr.roll(1,-1), .14*pr.roll(-1,-1),
        .30*f,.20*smooth(f),.15*(f-r).abs(),.20*standard(key.log()),
        .20*standard(value.log()),.15*standard(key.log()-value.log()),
    ]
    common=[
        .23*standard(high),.19*standard(normal),.14*standard(prev),.14*standard(nxt),
        .22*standard(f.mean((0,1))),.18*standard(smooth(normal)),
        .52*(cls==1),.52*(cls==2),.48*tag.roll(1),.48*tag.roll(-1),
        .29*unigram,.18*joint,.18*standard(freq(groups[2])),
        .14*standard(freq(groups[3])),.25*standard(unigram-joint),
        .21*torch.linspace(-1.,1.,n,device=pr.device)
    ]
    return torch.stack([a.expand_as(pr).half() for a in local+common],-1).flatten(0,1)

def bid_adjust(features,params,global_level,individual_level):
    # A separate intercept shifts the available row counts by head.
    head=params[:,0,None]
    weights=params[:,1:]
    mean=weights.mean(0,True)
    w=global_level*mean+individual_level*(weights-mean)
    return head+torch.bmm(features,w.half()[:,:,None]).squeeze(-1).float()

@torch.no_grad()
def sample(model,tok,mod,obj,doc,tasks,task):
    from __main__ import answer
    n=len(doc)
    ids=torch.tensor([doc],device="cuda")
    _,kv,q=prefill(model,ids,32)
    scores,side,res=obj.prepare(kv,q,dict(input_ids=ids,context_length=n))
    groups=mod.gram_groups(mod.lexical_rows(ids))
    cls=obj.tclass[ids.flatten().cpu()].cuda()
    boost=1+(cls>0).float()
    rank=obj.select(scores,obj.head_power)
    pos=torch.arange(n,device="cuda")
    norms=[]
    for i,(k,v) in enumerate(res):
        x=torch.cat((mod.rotary(k[0],pos,True),v[0].float()))-obj.params["mean"][i,:,None].float()
        z=(x@obj.params["basis"][i].float()).norm(dim=-1)
        z=z/z[:,4:-4].mean(-1,True).clamp_min(1e-6)
        norms.append(z.view(2,8,n).clamp_min(.01))
        rank[i]*=z.view(2,8,n).mean(0).clamp(.25,4.).pow(obj.power)
    rank*=boost
    rank[:,:,:4]=rank[:,:,-4:]=-1.
    rank=mod.share_budget(rank,groups,obj.repeat_discount)
    peaks=mod.sample_future(obj,kv,ids)
    feat=bid_features(scores,rank,peaks,cls,groups,torch.stack(norms))
    _,extra=obj.detail(kv,peaks*boost,1)
    def build(rows):
        counts,edge,step,mask,kc,vc,kg,vg=obj.pack(res,rank,rows)
        def quant(g):
            return (10*(g.float()/88).log2()).round().clamp(0,15).byte()
        gains=quant(kg)*16+quant(vg)
        buf=torch.frombuffer(bytearray(zlib.compress(gains.numpy(),1)),dtype=torch.uint8)
        core=(((counts,edge,step,mask,kc,vc,buf),side),extra)
        layers=obj.unpack(core)
        for (_,v),(_,yh,_) in zip(kv,layers):
            y=yh[0,:,4:-4]
            y.copy_((y.float()+.5*(v[0,:,4:-4].float().mean(1,True)-y.float().mean(1,True))).bfloat16())
        return [(k.clone(),v.clone()) for k,v,_ in layers]
    low=build(1)
    high=build((n-8)*288)
    del res,peaks
    goals=[]
    for j,s in enumerate(tasks[:task.get("questions",6)]):
        suffix,targets=answer(model,kv,n,s,length=4 if j<3 else 7)
        logit,state=response(model,kv,suffix,targets)
        goals.append((suffix,targets,logit.bfloat16(),state.bfloat16()))
    prior=rank.flatten(0,1).clamp_min(1e-20).log()
    assert feat.isfinite().all() and prior.isfinite().all()
    return prior,feat,low,high,goals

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
    p=torch.zeros(288,data[0][1].size(-1)+1,device="cuda")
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
            adj=bid_adjust(feat,p,1.,1.)
            score=rank+adj
            with torch.no_grad():
                count=int((n*rng.choice(task.get("rates",[285,288,292,385,485]))-420000)/15)
                threshold=score.flatten().topk(count).values.min()
                mask=(score>=threshold).float()
                smooth=((score-threshold)/tau).sigmoid()
                slope=smooth*(1-smooth)/tau
            delta=score-score.detach()
            correction=(delta*slope).sum()/slope.sum().clamp_min(1e-8)
            gate=(mask+slope*(delta-correction)).view(36,8,n)
            layers=[]
            for l,(a,b) in enumerate(zip(low,high)):
                m=gate[l,:,:,None].bfloat16()
                layers.append(tuple(u+m*(v-u) for u,v in zip(a,b)))
            if task.get("correct",True):
                layers=mod.corrected(layers,mask.detach().view(36,8,n),obj.dynamic)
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
                p[:,0]-=p[:,0].mean()
                p.clamp_(-2.5,2.5)
                history.append([float(loss),float(kl.mean()),float(err.mean()),float(adj.std())])
            del layers,gate,adj,pred,h,loss
        assert p.isfinite().all()
        snaps.append(p.detach().cpu().clone())
        torch.save(torch.stack(snaps),optdir/f"{part}.pt")
        print("epoch",part,epoch,torch.tensor(history).mean(0).tolist(),round(time.time()-t0,1),round(torch.cuda.max_memory_allocated()/2**30,1))

def program(code):
    code=swap(code,'        self.dynamic=asset.pop("dynamic").float().cuda()', '''        self.bid=asset.pop("bid").float().cuda()
        self.dynamic=asset.pop("dynamic").float().cuda()''')
    code=swap(code,"    plain = 0.0","""    plain = 0.0
    bid_strength = 1.
    bid_head = 1.
    bid_shared = 1.
    bid_local = 1.""")
    code=swap(code,'        stat2 = sample_future(self,kv,ids) if self.plain else stats','        stat2 = sample_future(self,kv,ids) if self.plain or self.bid_strength else stats')
    code=swap(code,'        for i, (k, v) in enumerate(residual):','''        norms=[]
        for i, (k, v) in enumerate(residual):''')
    code=swap(code,'            rank[i] *= (','''            norms.append(z.view(2,8,n).clamp_min(.01))
            rank[i] *= (''')
    code=swap(code,'        rank = share_budget(rank, groups, self.repeat_discount + self.share * float(fraction))','''        rank = share_budget(rank, groups, self.repeat_discount + self.share * float(fraction))
        if self.bid_strength:
            features=bid_features(scores,rank,stat2,cls,groups,torch.stack(norms))
            adjust=bid_adjust(features,self.bid,self.bid_shared,self.bid_local)
            adjust=adjust+(self.bid_head-1.)*self.bid[:,0,None]
            rank=rank*(adjust.view_as(rank)*self.bid_strength).clamp(-2.,2.).exp()''')
    return code+"\n"+inspect.getsource(bid_features)+"\n"+inspect.getsource(bid_adjust)

def merge(task):
    src=POOL/"results"/task["source"]
    dest=POOL/"results"/task["tag"]
    spec=read(src/"run.json")
    files=[src/f"{i}.pt" for i in range(spec["parts"])]
    records=torch.stack([torch.load(p,weights_only=True) for p in files])
    assert records.shape[:2]==(spec["parts"],spec["epochs"]) and records.isfinite().all()
    mean=records.mean(0)[-1]
    print("bid",mean.std(0).tolist(),mean.mean(0).tolist())
    torch.save(mean,dest/"mean.pt")
    save(dest/"source.json",dict(spec=spec,hashes=[sha(p) for p in files]))
    for name,parent in task["merge"].items():
        asset=torch.load(SUB/parent/"assets.pt",weights_only=True,map_location="cpu")
        asset["bid"]=mean.half()
        path=dest/(name+".pt")
        torch.save(asset,path)
        materialize(name,program((SUB/parent/"compress.py").read_text()),path)

def main(task):
    return merge(task) if "merge" in task else train(task)
