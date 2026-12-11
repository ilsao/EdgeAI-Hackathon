"""Cross-layer pre-RoPE K and V factorization for Qwen3-8B."""
import zlib
from concurrent.futures import ThreadPoolExecutor

import torch


def rotate(x, trig, inverse=False):
    c,s = trig
    a,b = x.float().chunk(2,-1)
    if inverse:
        return torch.cat((a*c+b*s,b*c-a*s),-1)
    return torch.cat((a*c-b*s,b*c+a*s),-1)


class KVCompressor:
    query_window = 1
    ranks = (384,576)

    def __init__(self, model, tokenizer):
        theta = float(model.config.rope_theta) if model is not None else 1000000.
        self.inv = theta ** (-torch.arange(0,128,2,device="cuda").float()/128)

    def trig(self, length):
        freq = torch.arange(length,device="cuda")[:,None]*self.inv
        return freq.cos(),freq.sin()

    @staticmethod
    def factors(matrix, rank, seed):
        # Deterministic randomized truncated SVD, with one power iteration and oversampling.
        rows, cols = matrix.shape
        sketch = min(rank+16,rows,cols)
        gen = torch.Generator(device=matrix.device).manual_seed(seed)
        omega = torch.randn(rows,sketch,device=matrix.device,generator=gen)
        def orth(a):
            return torch.linalg.qr(a,mode="reduced").Q
        q = orth(matrix.T @ omega)
        q = orth(matrix.T @ orth(matrix @ q))
        y = matrix @ q
        _,w = torch.linalg.eigh(y.T @ y)
        w = w[:,-rank:].flip(-1)
        return (y@w).bfloat16(), (q@w).T.bfloat16()

    @torch.no_grad()
    def compress(self, kv, queries, info):
        length = kv[0][0].shape[2]
        trig = self.trig(length)
        blocks = []
        with ThreadPoolExecutor(max_workers=6) as pool:
            for begin in range(0,len(kv),4):
                layers=kv[begin:begin+4]
                streams=[]
                for idx,rank in enumerate(self.ranks):
                    cols=1024*len(layers)
                    full=rank*(length+cols)>=length*cols
                    parts=[]
                    for pair in layers:
                        x=pair[idx][0]
                        if idx==0 and not full:
                            x=rotate(x,trig,True)
                        parts.append(x.transpose(0,1).reshape(length,1024))
                    matrix=torch.cat(parts,1)
                    arrays=(matrix.bfloat16(),) if full else self.factors(matrix.float(),rank,42+begin+idx)
                    streams.append(tuple(seal(t,pool) for t in arrays))
                blocks.append(streams)
        return length,blocks

    @torch.no_grad()
    def decompress(self, compressed):
        length,blocks = compressed
        trig=self.trig(length)
        result=[]
        with ThreadPoolExecutor(max_workers=6) as pool:
            for streams in blocks:
                parts=[]
                for idx,stream in enumerate(streams):
                    a=unseal(stream[0],pool)
                    approx=len(stream)==2
                    x=a.float()@unseal(stream[1],pool).float() if approx else a
                    x=x.reshape(length,-1,8,128).permute(1,2,0,3)
                    if idx==0 and approx:
                        x=rotate(x,trig)
                    parts.append(x.bfloat16())
                result.extend((k.unsqueeze(0),v.unsqueeze(0)) for k,v in zip(*parts,strict=True))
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
