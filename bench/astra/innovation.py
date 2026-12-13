"""Fit supplementary rate-limited residual coordinates on independent calibration."""
import torch
import time
from config import save
from dispatch import POOL
from profile_kv import module
from ctx_fit import data
from ctx_build import quant
from build import materialize,SUB

@torch.no_grad()
def learn(task):
    torch.backends.cuda.matmul.allow_tf32=True
    torch.cuda.set_per_process_memory_fraction(min(1.,35*2**30/torch.cuda.get_device_properties(0).total_memory))
    part=task["part"]
    stream=part%2
    torch.manual_seed(8807771+part)
    start=time.time()
    x,m,sc,y=data(task["source"],stream,14)
    del x
    n=12*16*1024
    rows=task.get("dims",192)
    p=module("asp_swift").KVCompressor(None,None).params
    importance=p["sensitivity"].float().view(1,288,1).clamp_min(1e-8)
    importance/=importance.mean()
    importance=importance.clamp(.04,25).pow(.32 if part>=2 else 0.)
    # Treat high-precision rows as known information. The response on which
    # the projector is trained is practically zero for such rows.
    for j in range(0,len(y),2048):
        sl=slice(j,j+2048)
        y[sl]=y[sl].float()*importance*(1-.96*m[sl].float())[:,:,None]
    y=y.flatten(1)
    width=rows+64
    b=torch.randn(y.size(1),width,device="cuda")
    orth=lambda a:torch.linalg.qr(a.float(),mode="reduced").Q.bfloat16()
    b=orth(b)
    print("starting pca",stream,len(y),time.time()-start)
    for step in range(6):
        a=orth(y[:n]@b)
        b=orth(y[:n].T@a)
    a=(y[:n]@b).float()
    vals,vecs=torch.linalg.eigh(a.T@a)
    mat=b.float()@vecs.flip(1)[:,:rows]
    t=y[n:]
    pred=(t@mat.bfloat16()).float()
    std=pred.square().mean(0).sqrt().clamp_min(.001)
    total=torch.zeros((),device="cuda")
    for block in t.split(1024):total.add_(block.float().square().sum())
    explained=(pred.square().sum(0).cumsum(0)/total)
    report=dict(stream=stream,importance=part>=2,r2=[float(explained[d-1]) for d in (32,64,96,128,192)],time=time.time()-start)
    print("calibration",report)
    scale=mat.abs().amax(0,True).clamp_min(1.e-7)/127
    q=(mat/scale).round().clamp(-127,127).to(torch.int8)
    out=POOL/"results"/task["tag"]
    save(out/f"{part}.json",report)
    torch.save(dict(q=q.cpu(),scale=scale.cpu(),importance=importance.float().cpu(),std=std.cpu()),out/f"{part}.pt")

def main(task):
    if not task.get("merge"):
        return learn(task)
    from innovation_build import program
    source=POOL/"results"/task["source"]
    root=POOL/"results"/task["tag"]
    parent=task.get("parent","asp_swift")
    orig=torch.load(SUB/parent/"assets.pt",map_location="cpu",weights_only=True)
    if task.get("quant",True):
        orig["packed_books"]={k:quant(orig.pop(k)) for k in ("keys","values")}
    for name,start in task["merge"].items():
        orig["innovation"]=[torch.load(source/f"{j}.pt",weights_only=True) for j in range(start,start+2)]
        path=root/(name+".pt")
        torch.save(orig,path)
        print(name,path.stat().st_size)
        materialize(name,program(parent),path)
