"""Correct systematic response errors with the local context of the PQ mask."""
import inspect
from pathlib import Path
import torch
import time
import random
from dynamic_fit import response,calibration
from common import load_model,tokenizer
from dispatch import POOL
from build import materialize,swap,SUB
from config import read,save,sha

SCALE=.065

def context_matrix(mask,z):
    # [288,n,d] with head-local and shared roles. No model access.
    def norm(x):
        sd,mu=torch.std_mean(x,-1,keepdim=True)
        return ((x-mu)/sd.clamp_min(.001)).clamp(-2.,2.)
    roles=mask[:,:,4:-4].float()
    support=roles.sum(1)
    local=norm(support)
    profile=norm(support.sum(0))
    length=roles.size(-1)
    x=z[4:-4].float()
    feat=[torch.ones_like(profile), .70*profile,.5*profile.roll(1),.4*profile.roll(-1),
          .4*norm(support[:12].sum(0)-support[-12:].sum(0)),
          .4*norm(x.square().mean(-1)), .4*norm((x*x.roll(1,0)).mean(-1)),
          .4*norm(x[:,0]), .4*norm(x[:,1]), .35*norm(x[:,2]), .35*norm(x[:,3]),
          .30*norm(x[:,4]), .30*norm(x[:,5]), .30*norm(x[:,6]), .3*norm(x[:,7]),
          .4*torch.linspace(-1.,1.,length,device=x.device)]
    feat.extend([1.35*roles,.55*local[:,None],roles.roll(1,-1)*.55,roles.roll(-1,-1)*.55])
    return torch.stack([f.expand_as(roles).bfloat16() for f in feat],-1)

def context_update(layers,features,params):
    out=[]
    for i,(k,v) in enumerate(layers):
        w=params[i].bfloat16()
        d=features[i]@w
        pair=[]
        for x,delta in zip((k,v),d.chunk(2,-1)):
            norm=x[0,:,4:-4].float().square().mean(1,True).clamp_min(1e-10).sqrt()
            delta=delta*norm.bfloat16()
            y=x[:,:,4:-4]+delta[None]
            pair.append(torch.cat((x[:,:,:4],y,x[:,:,-4:]),2))
        out.append(tuple(pair))
    return out

def train(task):
    torch.cuda.set_per_process_memory_fraction(min(1.,64*2**30/torch.cuda.get_device_properties(0).total_memory))
    part=task["part"]
    torch.manual_seed(54336+part)
    rng=random.Random(9854634+part)
    root=POOL/"results"
    out=root/task["tag"]
    model,tok=load_model().requires_grad_(False),tokenizer()
    data=calibration(task,model,tok)
    torch.cuda.empty_cache()
    theta=torch.zeros(36,8,20,256,device="cuda",requires_grad=True)
    if task.get("warm"):
        theta.data.copy_(torch.load(root/task["warm"]/"mean.pt",map_location="cuda",weights_only=True))
    lr=task.get("lr",.018)
    optim=torch.optim.AdamW([theta],lr=lr,betas=(.85,.987),weight_decay=.02,fused=True)
    epochs=task.get("epochs",4)
    order=[(i,j) for i,(_,_,s) in enumerate(data) for j in range(len(s))]
    history=[]
    data=[(layers,context_matrix(*ctx),goals) for layers,ctx,goals in data]
    for epoch in range(epochs):
        start=time.time()
        rng.shuffle(order)
        stats=[]
        for i,j in order:
            layers,mask,goals=data[i]
            suffix,targets,teacher,hidden=goals[j]
            optim.zero_grad(set_to_none=True)
            coeff=SCALE*theta.tanh()
            cache=context_update(layers,mask,coeff)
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


def program(raw):
    raw=swap(raw,'        self.dynamic=asset.pop("dynamic").float().cuda()', '''        self.context=asset.pop("context").float().cuda()
        self.dynamic=asset.pop("dynamic").float().cuda()''')
    raw=swap(raw,'    dynamic_gain=1.','''    context_gain=1.
    context_key=1.
    context_value=1.
    context_role=1.
    context_z=1.
    dynamic_gain=1.''')
    raw=swap(raw,'            return [(k,v,mask) for (k,v),(_,_,mask) in zip(raw,layers)]','''            layers=[(k,v,mask) for (k,v),(_,_,mask) in zip(raw,layers)]
        if self.context_gain:
            feat=context_matrix(coded_mask(payload),normalized(self,payload[0][0][1]))
            p=self.context*self.context_gain
            p[:,:,:7]*=self.context_role
            p[:,:,16:]*=self.context_role
            p[:,:,7:15]*=self.context_z
            p[:,:,:,:128]*=self.context_key
            p[:,:,:,128:]*=self.context_value
            pred=context_update([pair[:2] for pair in layers],feat,p)
            return [(k,v,mask) for (k,v),(_,_,mask) in zip(pred,layers)]''')
    return raw+"\n"+inspect.getsource(context_matrix)+"\n"+inspect.getsource(context_update)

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
    gains=SCALE*theta.tanh()
    print("trained scale",gains.std((0,1,3)))
    save(target/"source.json",dict(spec=spec,hashes=meta))
    for name,parent in task["merge"].items():
        asset=torch.load(SUB/parent/"assets.pt",weights_only=True,map_location="cpu")
        asset["context"]=gains.half()
        path=target/(name+".pt")
        torch.save(asset,path)
        materialize(name,program((SUB/parent/"compress.py").read_text()),path)

def main(task):
    return merge(task) if task.get("merge") else train(task)
