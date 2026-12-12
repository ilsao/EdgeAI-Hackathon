"""Fit on cached independent activations, then distill through a frozen Qwen continuation."""
import hashlib
import json
import os
import shutil
import sys
from pathlib import Path

import torch
import torch.nn.functional as F
from transformers import DynamicCache

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent))
sys.path.insert(0,str(HERE.parent/"highrate"))
from common import WORK,load_model,prefill,tokenizer
from screen import article
from compress import Transform,group_rows,restore,rows

OUT=WORK/"dckv_pilot"
CONFIGS=[("j128",True,128),("j84",True,84),("j64",True,64),("j42",True,42),
         ("j192",True,192),("s16",False,16)]


def calibrate(joint,rank):
    chunks=[]
    for shard in range(8):
        x=torch.load(WORK/"highrate_v1"/f"sample{shard}.pt",weights_only=True,mmap=True)
        chunks.append(x[:,:,::4].contiguous())
    data=torch.cat(chunks,2).cuda().float()
    x=group_rows(data.reshape(36,2,8,-1,128),joint)
    center=x.mean(1,keepdim=True)
    x=x-center
    block=x.unflatten(-1,(-1,128))
    scale=block.square().mean((1,3),keepdim=True).sqrt().clamp_min(1e-5).expand(-1,1,-1,128).flatten(-2)
    x=x/scale
    cov=x.transpose(1,2)@x/x.size(1)
    eig,basis=torch.linalg.eigh(cov)
    eig=eig.flip(-1).clamp_min(0)
    enc=basis.flip(-1)[:,:,:rank].contiguous()
    std=eig[:,:rank].sqrt().clamp_min(1e-5)[:,None]
    log_step=(std*.39).log()
    down=torch.randn(enc.size(0),rank,8,device="cuda")/rank**.5
    up=torch.zeros(enc.size(0),8,enc.size(1),device="cuda")
    params=dict(center=center,scale=scale,enc=enc,dec=enc.transpose(1,2).contiguous(),
                log_step=log_step,down=down,up=up)
    stats=dict(retained_energy=float(eig[:,:rank].sum()/eig.sum()),
               effective_rank50=float(((eig.cumsum(-1)<.5*eig.sum(-1,keepdim=True)).sum(-1)+1).float().mean()),
               calibration_positions=x.size(1))
    if joint:
        def correlation(i,j):
            block=cov[:,128*i:128*i+128,128*j:128*j+128]
            d=cov.diagonal(dim1=-2,dim2=-1).clamp_min(1e-7).sqrt()
            return float((block/(d[:,128*i:128*i+128,None]*d[:,None,128*j:128*j+128])).square().mean().sqrt())
        stats.update(cross_layer_k_corr_rms=correlation(0,2),within_layer_kv_corr_rms=correlation(0,1))
    return Transform(dict(joint=joint,params=params)).cuda(),x,std,stats


def export(net,folder):
    folder.mkdir(parents=True,exist_ok=True)
    values={k:p.detach().cpu().half().contiguous() for k,p in net.named_parameters()}
    assert all(t.isfinite().all() for t in values.values())
    torch.save(dict(joint=net.joint,params=values,tensor_wire=False),folder/"assets.pt")
    assert (folder/"assets.pt").stat().st_size<=100*2**20
    shutil.copyfile(HERE/"compress.py",folder/"compress.py")


def logits(model,kv,next_ids):
    cache=DynamicCache.from_legacy_cache(kv)
    return model(input_ids=next_ids,past_key_values=cache,use_cache=True).logits.float()[0]


@torch.no_grad()
def example(model,tok,index,n):
    ids=tok(article(index),return_tensors="pt").input_ids
    offset=(index*53)%max(1,ids.size(1)-n-16)
    ids=ids[:,offset:offset+n+16].cuda()
    assert ids.size(1)==n+16
    _,kv,q=prefill(model,ids[:,:n],window=1)
    suffix=ids[:,n:]
    teacher=logits(model,kv,suffix).cpu()
    return [(k.cpu(),v.cpu()) for k,v in kv],suffix.cpu(),teacher,[t.cpu() for t in q],hashlib.sha256(ids.cpu().numpy().tobytes()).hexdigest()


def objective(model,net,example,details=False):
    kv,suffix,teacher,qs,_=example
    kv=[(k.cuda(),v.cuda()) for k,v in kv]
    n=kv[0][0].size(2)
    x=rows(kv,4,n-16,net.joint)
    decoded,q=net(x)
    middle=restore(decoded,net.joint,4)
    rebuilt=[tuple(torch.cat((t[:,:,:4],middle[l,s][None],t[:,:,-16:]),2) for s,t in enumerate(pair)) for l,pair in enumerate(kv)]
    lp=logits(model,rebuilt,suffix.cuda()).log_softmax(-1)
    lq=teacher.cuda().log_softmax(-1)
    kl=F.kl_div(lp,lq,log_target=True,reduction="batchmean")
    recon=((decoded-x)/net.scale).square().mean()
    # Discrete Laplace proxy in bits per original scalar. Width adapts per component.
    b=q.detach().abs().mean(1,keepdim=True).clamp_min(.25)
    bits=(torch.log2(1+2/torch.expm1(1/b))+q.abs()/b/0.69314718).mean()*q.size(-1)/x.size(-1)
    result=dict(kl=float(kl.detach()),reconstruction=float(recon.detach()),rate_proxy=float(bits.detach()))
    if details:
        terms=torch.zeros(4,2,device="cuda",dtype=torch.float64)
        for l in range(0,36,4):
            k,v=(t[0].float() for t in kv[l]); a,bv=(t[0].float() for t in rebuilt[l])
            query=qs[l].cuda().reshape(8,4,128).float()
            z=query@k.transpose(1,2)/128**.5
            zz=query@a.transpose(1,2)/128**.5
            for j,(u,w) in enumerate(((k,a),(v,bv),(z,zz),(z.softmax(-1)@v,zz.softmax(-1)@bv))):
                terms[j,0]+=(u-w).square().sum()
                terms[j,1]+=u.square().sum()
        result["energy"]=terms.tolist()
    return kl+.02*recon+.003*bits,result


def main():
    idx=int(os.environ["SLURM_ARRAY_TASK_ID"])
    name,joint,rank=CONFIGS[idx]
    path=OUT/name
    path.mkdir(parents=True,exist_ok=True)
    torch.manual_seed(6613)
    torch.set_num_threads(8)
    net,x,std,stats=calibrate(joint,rank)
    model,tok=load_model().requires_grad_(False),tokenizer()
    train_examples=[example(model,tok,8100+i,(384,768,1024,1536)[i%4]) for i in range(24)]
    valid=[example(model,tok,9500+i,n) for i,n in enumerate((1024,2048,4096))]
    history=[]; checks={}
    def checkpoint(label):
        export(net,path/label)
        saved=Transform(torch.load(path/label/"assets.pt",weights_only=True)).cuda()
        with torch.no_grad():
            checks[label]=[objective(model,saved,v,True)[1] for v in valid]
        print(name,label,"valid KL",sum(r["kl"] for r in checks[label])/len(valid),flush=True)
    with torch.no_grad():
        adaptive=net.log_step.clone()
        net.log_step.copy_((std.square().mean(-1,keepdim=True).sqrt()*.39).log().expand_as(adaptive))
    checkpoint("uniform")
    with torch.no_grad():
        net.log_step.copy_(adaptive)
    checkpoint("pca")
    # x already contains centered, normalized calibration attributes.
    optim=torch.optim.AdamW([{"params":[net.enc,net.dec,net.down,net.up],"lr":.00012},
                             {"params":[net.log_step],"lr":.002}],weight_decay=0)
    for step in range(64):
        index=torch.randint(x.size(1),(64,),device="cuda")
        ref=x[:,index]*net.scale+net.center
        dec,q=net(ref)
        loss=((dec-ref)/net.scale).square().mean()+.0005*torch.log2(1+q.abs()).mean()
        optim.zero_grad(set_to_none=True);loss.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(),1.)
        optim.step()
        history.append(dict(phase="qat",step=step+1,loss=float(loss.detach())))
    checkpoint("qat")
    optim=torch.optim.AdamW([{"params":[net.enc,net.dec,net.down,net.up],"lr":.00007},
                             {"params":[net.log_step],"lr":.001}],weight_decay=0)
    for step in range(64):
        loss,m=objective(model,net,train_examples[(step*7)%24])
        assert torch.isfinite(loss)
        optim.zero_grad(set_to_none=True);loss.backward()
        if step==0:
            assert all(p.grad is not None and p.grad.isfinite().all() for p in (net.enc,net.dec,net.log_step))
            assert net.enc.grad.norm()>0
        torch.nn.utils.clip_grad_norm_(net.parameters(),1.)
        optim.step()
        history.append(dict(phase="distill",step=step+1,loss=float(loss.detach()),**m))
        if step+1 in (16,64):
            checkpoint(f"kl{step+1}")
    report=dict(arm=name,job=os.environ["SLURM_ARRAY_JOB_ID"],stats=stats,history=history,validation=checks,
                train_hashes=[e[-1] for e in train_examples],validation_hashes=[e[-1] for e in valid])
    (path/"training.json").write_text(json.dumps(report))
    print("done",name,flush=True)

if __name__=="__main__":main()
