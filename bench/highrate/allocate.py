"""Learn per-PC scalar quantizers, then select their rates by a calibrated RD Lagrangian."""
import os
from pathlib import Path
import torch
OUT=Path(os.environ["KV_WORK"])/"highrate_v1"
layer=int(os.environ["SLURM_ARRAY_TASK_ID"])
torch.manual_seed(115+layer)
x=torch.cat([torch.load(OUT/f"sample{i}.pt",mmap=True,weights_only=True)[layer,:,::2] for i in range(8)],1).cuda().float()
p=torch.load(OUT/f'book{layer}.pt',weights_only=True)
z=((x-p['mean'].cuda()[:,None])@p['basis'].cuda().float()).transpose(1,2).contiguous()
cost=[z.square().mean(-1)]
params={}
for bits in (1,2,4):
    levels=2**bits
    centers=torch.quantile(z,(torch.arange(levels,device="cuda")+.5)/levels,dim=-1).permute(1,2,0).contiguous()
    for iteration in range(6):
        ix=torch.searchsorted(((centers[:,:,1:]+centers[:,:,:-1])*.5).contiguous(),z)
        count=torch.zeros_like(centers).scatter_add_(2,ix,torch.ones_like(z))
        sums=torch.zeros_like(centers).scatter_add_(2,ix,z)
        centers=torch.where(count>0,sums/count.clamp_min(1),centers)
    centers=centers.half().float()
    ix=torch.searchsorted(((centers[:,:,1:]+centers[:,:,:-1])*.5).contiguous(),z)
    cost.append((z-centers.gather(2,ix)).square().mean(-1))
    params[str(bits)]=centers.half().cpu()
cost=torch.stack(cost,-1)
rates=torch.tensor([0,1,2,4],device="cuda")
for target in (.5,1,2):
    lo=torch.zeros(16,1,1,device="cuda")
    hi=cost[...,0].amax(1)[:,None,None]+1
    for _ in range(32):
        mid=(lo+hi)/2
        b=rates[(cost+mid*rates).argmin(-1)]
        excess=b.float().mean(1)[:,None,None]>target
        lo,hi=torch.where(excess,mid,lo),torch.where(excess,hi,mid)
    params['bits'+str(target)]=rates[(cost+hi*rates).argmin(-1)].byte().cpu()
torch.save(params,OUT/f'tc{layer}.pt')
