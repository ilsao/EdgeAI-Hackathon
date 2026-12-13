"""Train small temporal predictors of missing K/V components on calibration residuals."""
import os
import time
from pathlib import Path
import torch
from torch import nn
from dispatch import POOL
from config import save

def input_data(code,mask):
    x=code.float().flatten(1).clamp(-5,5)
    role=mask.flatten(1).float()
    return torch.cat((x,2*role),1)

def data(source,stream,stop):
    size=stop*16*1024
    x=torch.empty(size,1568,device="cuda",dtype=torch.bfloat16)
    mask=torch.empty(size,288,device="cuda",dtype=torch.bool)
    score=torch.empty(size,288,device="cuda",dtype=torch.float16)
    y=torch.empty(size,288,128,device="cuda",dtype=torch.bfloat16)
    root=POOL/"results"/source
    for i in range(stop):
        for j in range(16):
            source_index = i if stop!=14 or i<5 else i+2
            r=torch.load(root/f"{source_index}_{j}.pt",map_location="cpu",mmap=True,weights_only=True)
            sl=slice((i*16+j)*1024,(i*16+j+1)*1024)
            e=r["error"][:,:,8*stream:8*stream+8].contiguous().flatten(1,2)
            x[sl]=input_data(r["code"],r["mask"])
            mask[sl]=r["mask"].flatten(1)
            score[sl]=r["score"].flatten(1)
            y[sl]=e
        if i%4==3:print("read",i+1,round(torch.cuda.max_memory_allocated()/2**30,2))
    return x,mask,score,y

def network(hidden,bottleneck):
    return nn.Sequential(nn.Linear(1568,hidden),nn.SiLU(),nn.Linear(hidden,bottleneck),nn.SiLU(),nn.Linear(bottleneck,36864)).cuda()

def weighted_stream(sc,m,power):
    return ((sc.float().clamp(.1,32)**power)*(1.-m.float()*.65)).half()

@torch.no_grad()
def validate(net,X,Y,w,mask,start):
    net.eval()
    raw=torch.zeros(2,288,3,device="cuda")
    for j in range(start,len(X),1024):
        block=slice(j,j+1024)
        with torch.autocast("cuda",torch.bfloat16):
            p=net(X[block]).float().view(-1,288,128)
        y=Y[block].float()
        stats=torch.stack((p.square().sum(-1),(p*y).sum(-1),y.square().sum(-1)),2)
        for sel in (0,1):
            raw[sel]+=(stats*(w[block]*(mask[block]==sel)).float()[:,:,None]).sum(0)
    xx,xy,yy=raw.unbind(-1)
    alpha=(xy/xx.clamp_min(1e-6)).clamp(0.,1.4)
    before=yy.sum(-1)
    after=(yy+xx-2*xy).sum(-1)
    scaled=(yy+alpha.square()*xx-2*alpha*xy).sum(-1)
    return dict(raw=(1-after/before).tolist(),r2=(1-scaled/before).tolist(),alpha=alpha.mean(1).tolist()),alpha

def encode(net,alpha,mean,std,stream):
    packed=dict(alpha=alpha.view(2,36,8).half().cpu(),stream=torch.tensor(stream), mean=mean.half().cpu(),std=std.half().cpu())
    for i,layer in enumerate(net[::2]):
        matrix=layer.weight.detach().float()
        scale=matrix.abs().amax(-1,True).clamp_min(1e-7)/127
        for _ in range(2):
            q=(matrix/scale).round().clamp(-127,127)
            scale=((matrix*q).sum(1,True)/q.square().sum(1,True).clamp_min(1.)).clamp_min(2.e-7)
        packed[f"q{i}"]=q.to(torch.int8).cpu()
        packed[f"s{i}"]=scale.half().cpu()
        packed[f"b{i}"]=layer.bias.detach().half().cpu()
    return packed

def main(task):
    if task.get("merge"):
        from ctx_build import build
        return build(task)
    t0=time.time()
    part=task["part"]
    stream=part%2
    torch.manual_seed(314054+part)
    torch.cuda.set_per_process_memory_fraction(min(1.,34*2**30/torch.cuda.get_device_properties(0).total_memory))
    stop=task.get("shards",16)
    X,mask,sc,Y=data(task["source"],stream,stop)
    n=(stop-2)*16*1024
    dims=task.get("dims",[256,128])
    width=dims[stream]
    power=task.get("powers",[.52,.52,.05,.05])[part]
    epochs=task.get("epochs",26)
    w=weighted_stream(sc,mask,power)
    del sc
    std,mean=torch.std_mean(X[:n].float(),dim=0)
    std=std.clamp_min(.5)
    for block in X.split(8192):
        block.copy_((block.float()-mean)/std)
    net=network(768,width)
    optimizer=torch.optim.AdamW(net.parameters(),lr=.0016,weight_decay=.035,fused=True)
    batch=1024
    scheduler=torch.optim.lr_scheduler.OneCycleLR(optimizer,max_lr=.0018,epochs=epochs,steps_per_epoch=n//batch,pct_start=.11)
    print("start",stream,part,n,width,power,"seconds",time.time()-t0)
    best=-1.
    hist=[]
    out=POOL/"results"/task["tag"]
    for epoch in range(epochs):
        net.train()
        index=torch.randperm(n,device="cuda")
        lossacc=torch.zeros((),device="cuda")
        for ix in index.split(batch):
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast("cuda",torch.bfloat16):
                pred=net(X[ix]).view(-1,288,128)
            y=Y[ix].float()
            err=(pred.float()-y).square().mean(-1)
            loss=((err+0.04).sqrt()*w[ix]).mean()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(),1)
            optimizer.step()
            scheduler.step()
            lossacc+=loss.detach()
        stat,alpha=validate(net,X,Y,w,mask,n)
        stat.update(epoch=epoch,time=time.time()-t0,loss=float(lossacc)*batch/n,peak=float(torch.cuda.max_memory_allocated())/2**30)
        hist.append(stat)
        print("validation",stat)
        save(out/f"{part}.json",hist)
        score=stat["r2"][0]+.08*stat["r2"][1]
        if score>best+.00015:
            best=score
            torch.save(encode(net,alpha,mean,std,stream),out/f"{part}.pt")
        if epoch>6 and max(x["r2"][0] for x in hist[-5:]) < .995*max(x["r2"][0] for x in hist):
            print("early stop",epoch)
            break
