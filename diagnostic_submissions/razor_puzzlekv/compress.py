"""RazorAttention prefix storage. Expand the compensation token's multiplicity on restore."""
import zlib
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import torch


class KVCompressor:
    query_window = 1

    def __init__(self, model, tokenizer):
        asset=torch.load(Path(__file__).with_name("assets.pt"),weights_only=True,map_location="cpu")
        self.heads=asset["retrieval"].tolist()

    def groups(self, layers):
        return [[(i,h) for i in range(layers) for h in range(8) if self.heads[i][h]==keep]
                for keep in (False,True)]

    @staticmethod
    def recent(n):
        return max(4000,n//5)

    @torch.no_grad()
    def compress(self, kv, queries, info):
        n=kv[0][0].size(2)
        end=n-self.recent(n)
        batches=[]
        for keep,indices in zip((False,True),self.groups(len(kv)),strict=True):
            for i in range(0,len(indices),8):
                batch=[]
                for kind in (0,1):
                    items=[]
                    for layer,h in indices[i:i+8]:
                        x=kv[layer][kind][0,h]
                        if not keep and end>4:
                            avg=x[4:end].mean(0,keepdim=True,dtype=torch.float32).bfloat16()
                            x=torch.cat((x[:4],avg,x[end:]))
                        items.append(x)
                    # Unused lanes are zero and discarded after unpacking.
                    while len(items)<8:
                        items.append(torch.zeros_like(items[0]))
                    batch.append(torch.stack(items).unsqueeze(0))
                batches.append(tuple(batch))
        return n,len(kv),self.pack(batches)

    @torch.no_grad()
    def decompress(self, compressed):
        n,layers,packed=compressed
        source=iter(self.unpack(packed))
        end=n-self.recent(n)
        result=[tuple(torch.empty(1,8,n,128,device="cuda",dtype=torch.bfloat16) for _ in range(2))
                for _ in range(layers)]
        for keep,indices in zip((False,True),self.groups(layers),strict=True):
            for i in range(0,len(indices),8):
                pair=next(source)
                for lane,(layer,h) in enumerate(indices[i:i+8]):
                    for out,group in zip(result[layer],pair,strict=True):
                        x=group[0,lane]
                        dest=out[0,h]
                        if keep or end<=4:
                            dest.copy_(x)
                        else:
                            dest[:4]=x[:4]
                            dest[4:end]=x[4]
                            dest[end:]=x[5:]
        return result

    page = 32
    ranks = (16,14)

    def split(self,n):
        start=min(n,self.page)
        end=max(start,(n//self.page-1)*self.page)
        return start,end

    @torch.no_grad()
    def pack(self, batches):
        layers=[]
        with ThreadPoolExecutor(max_workers=6) as pool:
            for pair in batches:
                n=pair[0].size(2)
                start,end=self.split(n)
                parts=[]
                for x,rank in zip(pair,self.ranks,strict=True):
                    edge=seal(torch.cat((x[:,:,:start],x[:,:,end:]),2),pool)
                    if end==start:
                        parts.append((edge,))
                        continue
                    pages=x[0,:,start:end].reshape(-1,self.page,128).float()
                    _,vec=torch.linalg.eigh(pages @ pages.transpose(1,2))
                    left=vec[:,:,-rank:]
                    right=left.transpose(1,2) @ pages
                    parts.append((edge,seal(left.bfloat16(),pool),seal(right.bfloat16(),pool)))
                layers.append((n, parts))
        return layers

    @torch.no_grad()
    def unpack(self, packed):
        with ThreadPoolExecutor(max_workers=6) as pool:
            for n, pair in packed:
                start,_=self.split(n)
                restored=[]
                for stream in pair:
                    edge=unseal(stream[0],pool)
                    if len(stream)>1:
                        left,right=(unseal(v,pool).float() for v in stream[1:])
                        body=(left@right).bfloat16().reshape(1,8,-1,128)
                        edge=torch.cat((edge[:,:,:start],body,edge[:,:,start:]),2)
                    restored.append(edge)
                yield tuple(restored)


def seal(t, pool):
    buf = memoryview(t.detach().contiguous().view(torch.uint8).cpu().numpy()).cast("B")
    chunk = 1 << 20
    pieces = list(pool.map(lambda v: zlib.compress(v, 1),
                           (buf[i:i+chunk] for i in range(0,len(buf),chunk))))
    data = bytearray(b"".join(pieces))
    return tuple(t.shape), [len(v) for v in pieces], torch.frombuffer(data,dtype=torch.uint8)


def unseal(item, pool):
    shape, lengths, payload = item
    buf = memoryview(payload.cpu().numpy())
    pages, offset = [], 0
    for size in lengths:
        pages.append(buf[offset:offset+size])
        offset += size
    assert offset == len(buf)
    data = bytearray(b"".join(pool.map(zlib.decompress,pages)))
    return torch.frombuffer(data,dtype=torch.bfloat16).reshape(shape).to("cuda")
