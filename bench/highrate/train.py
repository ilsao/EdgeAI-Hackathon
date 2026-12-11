"""Fit activation-only pre-RoPE PCA and product codebooks on independent documents."""
import hashlib
import json
import os
import random
from pathlib import Path
import sys
import sysconfig

import torch
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from common import WORK, load_model, prefill, tokenizer
from calibration_scale import passage

OUT=WORK/"highrate_v1"
OUT.mkdir(exist_ok=True)
def corpus(i):
    if i%4 in (0,1):
        return passage(random.Random(80113+i),i,"zh" if i%4==1 else "en",i%4)[0].rsplit("\n",1)[0]
    files=sorted(p for p in Path(sysconfig.get_path("stdlib")).glob("**/*.py")
                 if "site-packages" not in p.parts and "test" not in p.parts and p.stat().st_size>9000)
    rng=random.Random(91237+i)
    return "\n".join(p.read_text(errors="replace") for p in rng.sample(files,3))

@torch.inference_mode()
def collect():
    shard=int(os.environ['SLURM_ARRAY_TASK_ID'])
    model,tok=load_model(),tokenizer()
    xs=[]; hashes=[]
    for i in range(shard,96,8):
        text=corpus(i)
        hashes.append((i,hashlib.sha256(text.encode()).hexdigest()))
        ids=tok(text,return_tensors="pt",truncation=True,max_length=4096).input_ids.cuda()
        _,kv,_=prefill(model,ids,window=1)
        pos=torch.linspace(8,len(ids[0])-1,128,device='cuda').long()
        freq=pos[:,None]*1000000**(-torch.arange(0,128,2,device='cuda')/128)
        cs,sn=freq.cos(),freq.sin()
        values=[]
        for k,v in kv:
            a,b=k[0,:,pos].float().chunk(2,-1)
            values.append(torch.cat((torch.cat((a*cs+b*sn,b*cs-a*sn),-1),v[0,:,pos].float())).half().cpu())
        xs.append(torch.stack(values))
    torch.save(torch.cat(xs,2),OUT/f"sample{shard}.pt")
    (OUT/f"corpus{shard}.json").write_text(json.dumps(hashes))

@torch.inference_mode()
def train():
    layer=int(os.environ['SLURM_ARRAY_TASK_ID'])
    torch.manual_seed(8301+layer)
    x=torch.cat([torch.load(OUT/f"sample{i}.pt",mmap=True,weights_only=True)[layer] for i in range(8)],1).cuda().float()
    mean=x.mean(1)
    x=x-mean[:,None]
    eig,basis=torch.linalg.eigh(x.transpose(1,2)@x)
    basis=basis.flip(-1).half().float()
    latent=x@basis
    scale=latent.square().mean(1).clamp_min(1e-8).pow(.25).half().float()
    z=latent/scale[:,None]
    out=dict(mean=mean.half().cpu(),basis=basis.half().cpu(),scale=scale.half().cpu())
    for d in (4,8):
        data=z.reshape(16,-1,d,128//d).permute(0,3,1,2).reshape(-1,z.size(1),d)
        books=[]
        for block in data.split(16):
            centers=block[:,torch.randperm(block.size(1),device='cuda')[:256]].clone()
            for epoch in range(12):
                batch=block[:,torch.randperm(block.size(1),device='cuda')[:4096]]
                index=(2*(batch@centers.transpose(1,2))-centers.square().sum(-1)[:,None]).argmax(-1)
                freq=torch.zeros_like(centers[:,:,:1])
                freq.scatter_add_(1,index[:,:,None],torch.ones_like(batch[:,:,:1]))
                sums=torch.zeros_like(centers).scatter_add_(1,index[:,:,None].expand_as(batch),batch)
                centers=torch.where(freq>0,sums/freq.clamp_min(1),centers)
            books.append(centers.half().cpu())
        out[str(d)]=torch.cat(books).reshape(16,128//d,256,d)
    torch.save(out,OUT/f"book{layer}.pt")
if __name__=='__main__':
    (collect if sys.argv[1]=='collect' else train)()
