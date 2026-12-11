"""Replay-based selection and standalone shared-transform / scalar KV codecs."""
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack
from pathlib import Path
import zlib

import torch
from transformers import DynamicCache


def rotary(x, positions, inverse=False):
    freq = positions.float()[:,None]*1000000**(-torch.arange(0,128,2,device=x.device)/128)
    co,si = freq.cos(), freq.sin()
    if inverse:
        si = -si
    a,b = x.float().chunk(2,-1)
    return torch.cat((a*co-b*si,b*co+a*si),-1)


def entropy(t):
    buf = memoryview(t.contiguous().cpu().view(torch.uint8).numpy()).cast("B")
    return torch.frombuffer(bytearray(zlib.compress(buf,1)),dtype=torch.uint8)


def restore(data,dtype,shape):
    return torch.frombuffer(bytearray(zlib.decompress(memoryview(data.cpu().numpy()))),dtype=dtype).reshape(shape).cuda()


def bytepack(x,bits):
    if bits == 3:
        lanes=x.reshape(-1,8).int()
        word=sum(lanes[:,i]<<(3*i) for i in range(8))
        return torch.stack((word.byte(),(word>>8).byte(),(word>>16).byte()),1)
    if bits == 1:
        x=x.reshape(-1,8)
        return sum(x[:,i]<<i for i in range(8))
    if bits == 4:
        return x[...,::2] | (x[...,1::2]<<4)
    if bits == 2:
        return x[...,::4] | (x[...,1::4]<<2) | (x[...,2::4]<<4) | (x[...,3::4]<<6)
    raise ValueError(bits)


def scalar(x,bits,is_key):
    n=len(x)
    if is_key:
        pad=(-n)%64
        if pad:
            x=torch.cat((x,x[-1:].expand(pad,-1)))
        groups=x.reshape(-1,64,128).transpose(1,2)
    else:
        groups=x.reshape(-1,64)
    low=groups.amin(-1,keepdim=True).half()
    step=((groups.amax(-1,keepdim=True).float()-low.float())/(2**bits-1)).half()
    codes=((groups.float()-low.float())/step.float().clamp_min(1e-12)).round().clamp(0,2**bits-1).byte()
    scales=torch.cat((low,step),-1)
    return bytepack(codes,bits).reshape(-1),scales.reshape(-1)


def unscalar(codes,scales,bits,is_key,n):
    scale=scales.reshape(-1,2).float()
    if bits==3:
        parts=codes.reshape(-1,3).int()
        word=parts[:,0]|(parts[:,1]<<8)|(parts[:,2]<<16)
        x=torch.stack([(word>>(3*i))&7 for i in range(8)],1).reshape(-1,64)
    else:
        x=torch.stack([(codes>>s)&(2**bits-1) for s in range(0,8,bits)],-1).reshape(-1,64)
    x=(scale[:,:1]+x.float()*scale[:,1:]).bfloat16()
    return x.reshape(-1,128,64).transpose(1,2).reshape(-1,128)[:n] if is_key else x.reshape(n,128)


class KVCompressor:
    query_window=32

    def __init__(self,model,tokenizer):
        asset=torch.load(Path(__file__).with_name("assets.pt"),weights_only=True,map_location="cpu")
        self.cfg=asset["config"]
        self.model=model
        self.tok=tokenizer
        self.params={k:v.cuda() for k,v in asset.items() if isinstance(v,torch.Tensor)}

        self.groups={}
        if "rate" in asset:
            for l,layer in enumerate(asset["rate"]):
                for h,allocation in enumerate(layer):
                    groups=[]
                    for bits in (1,2,4):
                        ix=(allocation==bits).nonzero().flatten().cuda()
                        if ix.numel():
                            centers=self.params[str(bits)][l,h,ix].float()
                            groups.append((bits,ix,centers,((centers[:,1:]+centers[:,:-1])*.5).contiguous()))
                    self.groups[l,h]=groups

    def tc(self,x,l,h):
        z=(x.float()-self.params["mean"][l,h])@self.params["basis"][l,h].float()
        packed=[]
        for bits,ix,centers,bounds in self.groups[l,h]:
            code=torch.searchsorted(bounds,z[:,ix].T.contiguous()).byte().flatten()
            code=torch.nn.functional.pad(code,(0,(-len(code))%(8//bits)))
            packed.append(bytepack(code,bits).flatten())
        return torch.cat(packed) if packed else torch.empty(0,dtype=torch.uint8,device=x.device)

    def untc(self,take,col,n,l,h):
        z=torch.zeros(n,128,device="cuda")
        for bits,ix,centers,_ in self.groups[l,h]:
            count=n*len(ix)
            packed=take(col,(count*bits+7)//8)
            code=torch.stack([(packed>>i)&(2**bits-1) for i in range(0,8,bits)],-1).reshape(-1)[:count]
            z[:,ix]=centers.gather(1,code.long().reshape(-1,n)).T
        return z@self.params["basis"][l,h].float().T+self.params["mean"][l,h]

    @torch.inference_mode()
    def importance(self,kv,queries,info):
        n=kv[0][0].size(2)
        scores=torch.empty(len(kv),8,n,device="cuda")
        if self.cfg["select"]=="tail":
            for l,((key,_),q) in enumerate(zip(kv,queries,strict=True)):
                dots=q[0].reshape(8,-1,128) @ key[0].transpose(1,2)
                scores[l]=(dots.float()/128**.5).softmax(-1).amax(1)
            return scores
        ids=torch.as_tensor(info["input_ids"],device="cuda").reshape(1,-1)
        assert ids.size(1)==n
        inst=self.tok.encode("\n\nRepeat the preceding passage exactly, starting here:\n",add_special_tokens=False)
        suffix=self.tok.encode("<|im_end|>\n<|im_start|>assistant\n",add_special_tokens=False)
        grams=[]
        for layer in self.model.model.layers:
            # Local compression-only temporaries. Output weights never enter assets or decompression.
            w=layer.self_attn.o_proj.weight.reshape(-1,32,128).transpose(0,1).float()
            grams.append(w.transpose(1,2)@w)
        for start in range(0,n,1024):
            stop=min(n,start+1024)
            replay=torch.cat((ids.new_tensor([inst]),ids[:,max(0,start-8):start],ids.new_tensor([suffix]),ids[:,start:stop]),1)
            cache=DynamicCache.from_legacy_cache(kv)
            def score_hook(module,args,kw,output):
                l=module.layer_idx
                h=kw["hidden_states"]
                q=module.q_norm(module.q_proj(h).view(1,-1,32,128)).transpose(1,2)
                co,si=kw["position_embeddings"]
                a,b=q.chunk(2,-1)
                q=q*co[:,None]+torch.cat((-b,a),-1)*si[:,None]
                q=q[0].reshape(8,4,-1,128)
                keys=cache.layers[l].keys[0]
                local=torch.cat((keys[:,:min(4,start)],keys[:,start:stop],keys[:,n:]),1)
                skip=min(4,start)
                end=skip+stop-start
                value=kv[l][1][0,:,start:stop].float()[:,None]
                gram=grams[l].reshape(8,4,128,128)
                influence=((value@gram)*value).sum(-1).clamp_min(0).sqrt()
                residual_norm=h[0].float().norm(dim=-1).clamp_min(1e-6)
                peak=scores.new_zeros(8,stop-start)
                positions=torch.arange(replay.size(1),device="cuda")
                for i in range(0,replay.size(1),128):
                    qq=q[:,:,i:i+128]
                    logits=(qq.flatten(1,2) @ local.transpose(1,2)).reshape(8,4,qq.size(2),-1).float()/128**.5
                    logits[...,end:].masked_fill_(positions[None,:]>positions[i:i+128,None],-torch.inf)
                    prob=logits.softmax(-1)[...,skip:end]
                    weighted=prob*influence[:,:,None]/residual_norm[i:i+qq.size(2)][None,None,:,None]
                    peak=torch.maximum(peak,weighted.amax((1,2)))
                scores[l,:,start:stop]=peak
            with ExitStack() as stack:
                for layer in self.model.model.layers:
                    handle=layer.self_attn.register_forward_hook(score_hook,with_kwargs=True)
                    stack.callback(handle.remove)
                self.model.model(input_ids=replay,past_key_values=cache,use_cache=True)
            del cache
        return scores

    def choose(self,s):
        n=s.size(-1)
        if self.cfg["keep"]==1:
            return torch.ones_like(s,dtype=torch.bool)
        s=s.clone()
        s[:,:,:4]=torch.inf
        s[:,:,-8:]=torch.inf
        k=min(s.numel(),max(s.size(0)*8*min(n,12),round(s.numel()*self.cfg["keep"])))
        mask=torch.zeros_like(s.flatten(),dtype=torch.bool)
        mask[s.flatten().topk(k,sorted=False).indices]=True
        return mask.view_as(s)

    def pq(self,x,l,h,d):
        basis=self.params["basis"][l,h].float()
        z=(x.float()-self.params["mean"][l,h])@basis/self.params["scale"][l,h]
        book=self.params["book"][l,h].float()
        groups=128//d
        offset=book.square().sum(-1)[:,None]
        codes=[]
        for block in z.split(512):
            a=block.reshape(-1,d,groups).permute(2,0,1)
            codes.append((2*(a@book.transpose(1,2))-offset).argmax(-1).T.byte())
        return torch.cat(codes).reshape(-1)

    def unpq(self,codes,l,h,d):
        g=128//d
        book=self.params["book"][l,h]
        x=book[torch.arange(g,device="cuda")[None],codes.reshape(-1,g).long()].transpose(1,2).reshape(-1,128)
        return (x.float()*self.params["scale"][l,h])@self.params["basis"][l,h].float().T+self.params["mean"][l,h]

    @torch.inference_mode()
    def compress(self,kv,queries,info):
        scores=self.importance(kv,queries,info) if self.cfg["keep"]<1 else torch.ones(len(kv),8,kv[0][0].size(2),device="cuda")
        return self.encode(kv,self.choose(scores))

    def encode(self,kv,mask):
        with ThreadPoolExecutor(max_workers=4) as pool:
            return self.encode_fields(kv,mask,pool)

    def encode_fields(self,kv,mask,pool):
        n=mask.size(-1)
        counts=mask.sum(-1).tolist()
        blocks=[]
        for l,(key,value) in enumerate(kv):
            fields=[[] for _ in range(6)]
            for h in range(8):
                ix=mask[l,h].nonzero().flatten()
                exact=(ix<4)|(ix>=n-8)
                pos=ix[~exact]
                fields[0].append((pos-torch.cat((pos.new_zeros(1),pos))[:-1]).short())
                fields[1].append(torch.stack((key[0,h,ix[exact]],value[0,h,ix[exact]])).reshape(-1))
                if not len(pos):
                    continue
                for j,x in enumerate((key[0,h,pos],value[0,h,pos])):
                    if j==0 and self.cfg["pre"]:
                        x=rotary(x,pos,True).bfloat16()
                    d=self.cfg["group"]
                    if d==-1:
                        code=self.tc(x,l,8*j+h)
                    elif d:
                        code=self.pq(x,l,8*j+h,d)
                    else:
                        code,scales=scalar(x,self.cfg["bits"],j==0)
                        fields[4+j].append(scales)
                    fields[2+j].append(code)
            blocks.append([pool.submit(entropy,torch.cat(col).contiguous().cpu()) if col and any(t.numel() for t in col) else torch.empty(0,dtype=torch.uint8) for col in fields])
        return n,counts,[[x if isinstance(x,torch.Tensor) else x.result() for x in layer] for layer in blocks]

    @torch.inference_mode()
    def decompress(self,compressed):
        n,counts,blocks=compressed
        def inflate(buf):
            return bytearray(zlib.decompress(memoryview(buf.numpy())))
        with ThreadPoolExecutor(max_workers=4) as pool:
            fields=[[pool.submit(inflate,buf) if len(buf) else None for buf in layer] for layer in blocks]
            return self.decode_fields(n,counts,fields)

    def decode_fields(self,n,counts,blocks):
        result=[]
        for l,(sizes,block) in enumerate(zip(counts,blocks,strict=True)):
            offset=[0]*6
            data=[torch.frombuffer(buf.result(),dtype=dt).cuda() if buf is not None else None for buf,dt in zip(block,
                  (torch.int16,torch.bfloat16,torch.uint8,torch.uint8,torch.float16,torch.float16),strict=True)]
            def take(col,size):
                start=offset[col]
                offset[col]+=size
                return data[col][start:start+size]
            width=max(sizes)
            k=torch.zeros(1,8,width,128,device="cuda",dtype=torch.bfloat16)
            v=torch.zeros_like(k)
            for h,count in enumerate(sizes):
                ne=min(12,n)
                m=count-ne
                edge=take(1,2*ne*128).reshape(2,ne,128)
                for j,out in enumerate((k,v)):
                    out[0,h,:min(4,n)]=edge[j,:min(4,n)]
                    out[0,h,min(4,n)+m:count]=edge[j,min(4,n):]
                if m==0:
                    continue
                pos=take(0,m).long().cumsum(0)
                for j,out in enumerate((k,v)):
                    d=self.cfg["group"]
                    bits=self.cfg["bits"]
                    if d==-1:
                        x=self.untc(take,2+j,m,l,8*j+h)
                    elif d:
                        x=self.unpq(take(2+j,m*(128//d)),l,8*j+h,d)
                    else:
                        rows=(m+63)//64*128 if j==0 else m*2
                        x=unscalar(take(2+j,rows*64*bits//8),take(4+j,rows*2),bits,j==0,m)
                    if j==0 and self.cfg["pre"]:
                        x=rotary(x,pos)
                    out[0,h,4:4+m]=x.bfloat16()
            assert all(o==(v.numel() if v is not None else 0) for o,v in zip(offset,data,strict=True))
            if min(sizes)==width:
                result.append((k,v))
            else:
                mask=torch.arange(width,device="cuda")[None,:]<torch.tensor(sizes,device="cuda")[:,None]
                result.append((k,v,mask[None]))
        return result
