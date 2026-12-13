"""Learn lower-bit product codes after the shared sketch using calibration KV only."""
import json
import os
from pathlib import Path
import torch
from config import FILES
from dispatch import POOL
from profile_kv import module
from build import HERE,materialize,swap

def cluster(x,g,limit):
    dim=128//g
    raw=x[...,:g*dim].view(8,-1,dim,g).permute(0,3,1,2).reshape(8*g,-1,dim)
    books=[]
    for batch in raw.split(16):
        table=batch[:,torch.randperm(batch.size(1),device="cuda")[:limit]].clone()
        for step in range(28):
            sub=batch[:,torch.randperm(batch.size(1),device="cuda")[:8192]]
            logits=2*(sub@table.transpose(1,2))-table.square().sum(-1)[:,None]
            ix=logits.argmax(-1)
            counts=torch.zeros_like(table[:,:,:1]).scatter_add_(1,ix[:,:,None],torch.ones_like(sub[:,:,:1]))
            num=torch.zeros_like(table).scatter_add_(1,ix[:,:,None].expand_as(sub),sub)
            table=torch.where(counts>0,num/counts.clamp_min(1),table)
        books.append(table.half().cpu())
    return torch.cat(books).view(8,g,limit,dim)

@torch.no_grad()
def fit(task):
    part=task["part"]
    torch.manual_seed(164931+part)
    mod=module("asp_base")
    o=mod.KVCompressor(None,None)
    p=o.params
    root=Path(os.environ["KV_WORK"])
    data=[torch.load(root/"transfer"/tag/f"{i}.pt",weights_only=True,mmap=True)[0] for tag in ("1016884","1017008") for i in range(16)]
    n=sum(x.size(2) for x in data)
    reduced=torch.zeros(n,256,device="cuda")
    source={}
    for i in range(36):
        acts=torch.cat([item[i] for item in data],1).cuda().float()
        y=(acts-p["mean"][i,:,None])@p["basis"][i].float()
        z=(y/p["rms"][i,:,None]).transpose(0,1).reshape(n,-1)
        reduced+=(z.bfloat16()@p["map"][i]).float()
        if i%task["parts"]==part:
            source[i]=y
    a=(reduced/p["sigma"]).view(n,-1,64)
    s=(a.abs().amax(-1,True).clamp_min(1e-7)/7).half()
    code=((a/s).round().clamp(-7,7)*s).flatten(1)
    low=(code*p["sigma"]).bfloat16()
    for i,y in source.items():
        shared=(low@p["map"][i].T).view(n,16,128).transpose(0,1).float()*p["rms"][i,:,None]
        residual=y-shared
        z=(residual@p["rotate"][i].float())/p["scale"][i,:,None]
        books={}
        for key,x,groups in (("keys",z[:8],8),("values",z[8:],6)):
            for limit in (16,64):
                books[key+str(limit)]=cluster(x,groups,limit)
            groups//=2
            books[key+"half"]=cluster(x,groups,256)
        torch.save(books,POOL/"results"/task["tag"]/f"{i}.pt")
        print("coarse",i,n,tuple(z.shape),float(z.std()))

def program(mode):
    code=(FILES/"asp_trained"/"compress.py").read_text()
    nk,nv,bk,bv=mode
    stride=nk*bk+nv*bv
    new="""    x = torch.cat((k,v),1)
    packed = []
    for t,bits in ((k,KBITS),(v,VBITS)):
        if bits==8:
            packed.append(t)
        elif bits==4:
            packed.append(t[:,::2]+16*t[:,1::2])
        else:
            y=t.flatten()
            pad=(-y.numel())%4
            a,b,c,d=torch.nn.functional.pad(y,(0,pad)).view(-1,4).unbind(1)
            packed.append(torch.stack((a+(b<<6),(b>>2)+(c<<4),(c>>4)+(d<<2)),1))
    ans=(*packed,g)""".replace("KBITS",str(bk)).replace("VBITS",str(bv))
    a=code.index('    ans = ans_encode(counts, k, v, g, obj.params["enc"])')
    b=code.index('    edge_blob = None',a)
    code=code[:a]+new+"\n"+code[b:]
    code=swap(code,'        k, v, g = ans','''        def un(t,bits,groups):
            if bits==8:
                return t
            if bits==4:
                return torch.stack((t%16,t//16),-1).flatten(1)
            a,b,c=t.unbind(1)
            vals=torch.stack((a%64,(a>>6)+((b%16)<<2),(b>>4)+((c%4)<<4),c>>2),1)
            rows=sum(sum(s) for s in counts)
            return vals.flatten()[:rows*groups].view(rows,groups)
        k=un(ans[0],KBITS,NKEY)
        v=un(ans[1],VBITS,NVAL)
        g=ans[2]'''.replace("KBITS",str(bk)).replace("VBITS",str(bv)).replace("NKEY",str(nk)).replace("NVAL",str(nv)))
    code=swap(code,"    price = 15","    price = "+str(stride/8+1.45))
    code=swap(code,"    residual_budget = 291","    residual_budget = 294")
    code=swap(code,"        return self.repack(packet)","        return self.repack(packet)")
    return code

def build(task):
    src=task["source"]
    files=[torch.load(POOL/"results"/src/f"{i}.pt",weights_only=True) for i in range(36)]
    for name,mode in [("asp_code4",(8,6,4,4)),("asp_code6",(8,6,6,6)),("asp_code8s",(4,3,8,8)),("asp_codek",(8,6,8,4))]:
        a=torch.load(FILES/"asp_base/assets.pt",weights_only=True)
        for k,g,b in zip(("keys","values"),mode[:2],mode[2:]):
            if b==8 and g in (6,8):
                continue
            index=k+("half" if b==8 else str(1<<b))
            factor={4:1.19,6:1.08,8:1.14}[b]
            a[k]=(torch.stack([x[index] for x in files]).float()*factor).half()
        p=POOL/"results"/task["tag"]/(name+".pt")
        torch.save(a,p)
        materialize(name,program(mode),p)
        print(name,p.stat().st_size)

def main(task):
    if task["coarse"]=="fit":
        fit(task)
    else:
        build(task)
