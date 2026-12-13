"""Package a nonlinear residual decoder and the reference codebooks within 100 MiB."""
from pathlib import Path
import hashlib
import torch
from build import SUB,materialize,swap
from dispatch import POOL

METHODS = '''
    ctx_k=0.85
    ctx_v=0.7
    ctx_known=0.25

    def contextual(self,layers,side,support):
        if not self.ctx_k and not self.ctx_v:
            return layers
        z=normalized(self,side)
        n=len(z)
        pos=torch.arange(n,device=z.device)
        code=torch.cat((z,z.roll(1,0),z.roll(2,0),z.roll(-1,0),
                        sum(z.roll(j,0) for j in range(3,9))/6),1)
        x=torch.cat((code.clamp(-5,5),support.flatten(0,1).T.float()*2),1)
        for j,factor in enumerate((self.ctx_k,self.ctx_v)):
            if not factor:
                continue
            net=self.context[j]
            h=((x-net["mean"])/net["std"]).bfloat16()
            for u in range(2):
                h=torch.nn.functional.silu(torch.nn.functional.linear(h,net[f"w{u}"],net[f"b{u}"]))
            for i in range(36):
                lo,hi=net["alpha"][:,i].float().unbind(0)
                gain=torch.where(support[i],hi[:,None]*self.ctx_known,lo[:,None])
                sl=slice(i*1024,(i+1)*1024)
                e=torch.nn.functional.linear(h,net["w2"][sl],net["b2"][sl])
                e=e.float().view(n,8,128).transpose(0,1)
                sl=slice(8*j,8*j+8)
                delta=(e*self.params["rms"][i,sl,None])@self.params["inverse"][i,sl].float()
                if not j:
                    delta=rotary(delta,pos)
                y=layers[i][j][0,:,4:-4]
                y.copy_((y.float()+delta[:,4:-4]*(gain[:,4:-4,None]*factor)).bfloat16())
        return layers

'''

def program(code):
    code=swap(code,'        center = asset.pop("center")','''        self.context=[]
        for table in asset.pop("ctx"):
            net={k:v.cuda() for k,v in table.items()}
            for j in range(3):
                net[f"w{j}"]=(net.pop(f"q{j}").float()*net.pop(f"s{j}")).bfloat16()
                net[f"b{j}"]=net[f"b{j}"].bfloat16()
            self.context.append(net)
        if "packed_books" in asset:
            for key,(q,scale) in asset.pop("packed_books").items():
                asset[key]=(q.float()*scale).half()
        center = asset.pop("center")''')
    code=swap(code,'        return layers\n\n    @torch.inference_mode()\n    def repack(','''        return self.contextual(layers,payload[0][0][1],coded_mask(payload))
'''+METHODS+'''    @torch.inference_mode()
    def repack(''')
    return code

def quant(t):
    a=t.float()
    s=(a.abs().amax(-2,True)/127).clamp_min(1.e-7)
    for _ in range(3):
        q=(a/s).round().clamp(-127,127)
        s=((a*q).sum(-2,True)/q.square().sum(-2,True).clamp_min(1)).clamp_min(1.e-7)
    return q.to(torch.int8),s.half()

def build(task):
    src=POOL/"results"/task["source"]
    table=[torch.load(src/f"{p}.pt",weights_only=True) for p in task.get("indices",[0,1])]
    assert [int(t["stream"]) for t in table]==[0,1]
    for name,parent in task["merge"].items():
        asset=torch.load(SUB/parent/"assets.pt",weights_only=True,map_location="cpu")
        asset["ctx"]=table
        if task.get("int8",parent in ("asp_nonlocal","asp_mixnative","asp_quick")):
            asset["packed_books"]={key:quant(asset.pop(key)) for key in ("keys","values")}
        out=POOL/"results"/task["tag"]/(name+".pt")
        torch.save(asset,out)
        print(name,out.stat().st_size,hashlib.sha256(out.read_bytes()).hexdigest())
        materialize(name,program((SUB/parent/"compress.py").read_text()),out)
