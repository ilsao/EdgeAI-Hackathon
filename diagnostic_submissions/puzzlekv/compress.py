"""Page-wise post-RoPE factorization with dense sink and local pages."""
from concurrent.futures import ThreadPoolExecutor
import zlib

import torch


class KVCompressor:
    query_window = 1
    page = 32
    ranks = (16,14)

    def __init__(self, model, tokenizer):
        pass

    def split(self,n):
        start=min(n,self.page)
        end=max(start,(n//self.page-1)*self.page)
        return start,end

    @torch.no_grad()
    def compress(self, kv, queries, info):
        layers=[]
        with ThreadPoolExecutor(max_workers=6) as pool:
            for pair in kv:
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
                layers.append(parts)
        return n,layers

    @torch.no_grad()
    def decompress(self, compressed):
        n,layers=compressed
        start,_=self.split(n)
        result=[]
        with ThreadPoolExecutor(max_workers=6) as pool:
            for pair in layers:
                restored=[]
                for stream in pair:
                    edge=unseal(stream[0],pool)
                    if len(stream)>1:
                        left,right=(unseal(v,pool).float() for v in stream[1:])
                        body=(left@right).bfloat16().reshape(1,8,-1,128)
                        edge=torch.cat((edge[:,:,:start],body,edge[:,:,start:]),2)
                    restored.append(edge)
                result.append(tuple(restored))
        return result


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
