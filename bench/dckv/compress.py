"""Grouped pre-RoPE transform codec. All document-dependent data lives in the packet."""
from pathlib import Path
import zlib

import numpy as np
import torch
import torch.nn.functional as F


def rotate(x, cos, sin):
    a, b = x.chunk(2, dim=-1)
    return torch.cat((a*cos-b*sin,b*cos+a*sin), dim=-1)


def phase(start, stop, device):
    inv = 1000000.0 ** (-torch.arange(0,128,2,device=device,dtype=torch.float32)/128)
    theta = torch.arange(start,stop,device=device,dtype=torch.float32)[:,None]*inv
    return theta.cos(),theta.sin()


def group_rows(x, joint):
    # [layers, K/V, heads, tokens, dim] -> [groups, tokens, features]
    l,_,h,n,d=x.shape
    if joint:
        return x.reshape(l//2,2,2,h,n,d).permute(0,3,4,1,2,5).reshape(l//2*h,n,4*d)
    return x.reshape(l*2*h,n,d)


def ungroup(x, joint):
    n=x.size(1)
    if joint:
        return x.reshape(18,8,n,2,2,128).permute(0,3,4,1,2,5).reshape(36,2,8,n,128)
    return x.reshape(36,2,8,n,128)


def rows(kv, start, stop, joint):
    device=kv[0][0].device
    co,si=phase(start,stop,device)
    x=torch.stack([torch.stack((rotate(k[0,:,start:stop].float(),co,-si),
                                v[0,:,start:stop].float())) for k,v in kv])
    return group_rows(x,joint)


def restore(x,joint,start):
    a=ungroup(x,joint)
    co,si=phase(start,start+x.size(1),x.device)
    return torch.stack((rotate(a[:,0],co,si),a[:,1]),dim=1).bfloat16()


class Transform(torch.nn.Module):
    def __init__(self, state):
        super().__init__()
        self.joint=state["joint"]
        for k,v in state["params"].items():
            self.register_parameter(k,torch.nn.Parameter(v.float(),requires_grad=k not in ("center","scale")))

    def quantize(self, x):
        normalized=(x-self.center)/self.scale
        y=normalized @ self.enc
        step=self.log_step.clamp(-8,6).exp()
        u=y/step
        c=u.clamp(-8,7)
        q=c+(c.round()-c).detach()
        return q, q*step

    def decode(self,z):
        value=z @ self.dec
        if hasattr(self,"up"):
            value=value+F.gelu(z @ self.down) @ self.up
        return value*self.scale+self.center

    def forward(self,x):
        q,z=self.quantize(x)
        return self.decode(z),q


class KVCompressor:
    def __init__(self,model,tokenizer):
        self.init_from(torch.load(Path(__file__).with_name("assets.pt"),map_location="cpu",weights_only=True))

    def init_from(self,state):
        self.transform=Transform(state).requires_grad_(False).cuda().eval()
        self.tensor_wire=state.get("tensor_wire",True)

    @torch.inference_mode()
    def compress(self,kv,queries,info):
        n=kv[0][0].size(2)
        first=min(n,4)
        end=max(first,n-16)
        edges=torch.stack([torch.stack([torch.cat((t[0,:,:first],t[0,:,end:]),1)
                                       for t in layer]) for layer in kv]).cpu().contiguous()
        blocks=[]
        for start in range(first,end,512):
            mini=rows(kv,start,min(start+512,end),self.transform.joint)
            q=self.transform.quantize(mini)[0].to(torch.int8)
            # Component-major streams improve entropy coding across positions.
            q=(q.transpose(1,2).contiguous().flatten().to(torch.uint8)&15)
            if q.numel()%2:
                q=F.pad(q,(0,1))
            packed=(q[::2]|(q[1::2]<<4)).cpu().numpy().tobytes()
            compressed=zlib.compress(packed,1)
            use=len(compressed)<len(packed)
            stream=compressed if use else packed
            blocks.append((use,torch.frombuffer(bytearray(stream),dtype=torch.uint8) if self.tensor_wire else stream))
        return n,edges,blocks

    @torch.inference_mode()
    def decompress(self,packet):
        n,edges,blocks=packet
        g,_,rank=self.transform.enc.shape
        first=min(n,4)
        end=max(first,n-16)
        out=torch.empty(36,2,8,n,128,device="cuda",dtype=torch.bfloat16)
        out[:,:,:,:first]=edges[:,:,:,:first]
        out[:,:,:,end:]=edges[:,:,:,first:]
        for start,(use,data) in zip(range(first,end,512),blocks,strict=True):
            count=min(512,end-start)
            data=data.numpy().tobytes() if isinstance(data,torch.Tensor) else data
            raw=zlib.decompress(data) if use else data
            assert len(raw)==(g*rank*count+1)//2
            b=torch.from_numpy(np.frombuffer(raw,dtype=np.uint8).copy()).cuda()
            q=torch.stack((b&15,b>>4),dim=-1).flatten()[:g*rank*count].view(g,rank,count)
            q=((q.to(torch.int8)^8)-8).transpose(1,2).float()
            z=q*self.transform.log_step.clamp(-8,6).exp()
            out[:,:,:,start:start+count]=restore(self.transform.decode(z),self.transform.joint,start)
        return [(k.unsqueeze(0),v.unsqueeze(0)) for k,v in out.unbind()]
