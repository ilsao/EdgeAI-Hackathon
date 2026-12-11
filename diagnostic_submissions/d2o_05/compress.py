"""D2O prompt-stage codec for Qwen3 GQA, using all causal prefix queries."""
import math
import zlib
from concurrent.futures import ThreadPoolExecutor

import torch
import torch.nn.functional as F


def attention_stats(kv, queries):
    scores, variances = [], []
    for (key, _), query in zip(kv, queries, strict=True):
        _, heads, length, dim = key.shape
        assert query.shape[2] == length
        groups = query.shape[1] // heads
        q = query.reshape(heads, groups, length, dim)
        columns = torch.zeros(heads, groups, length, device=key.device, dtype=torch.float32)
        pos = torch.arange(length, device=key.device)
        for start in range(0, length, 128):
            end = min(length, start + 128)
            part = q[:, :, start:end].reshape(heads, -1, dim)
            logits = torch.bmm(part, key[0, :, :end].transpose(1, 2)).float()
            logits = logits.view(heads, groups, end-start, end).mul_(dim**-0.5)
            logits.masked_fill_(pos[:end] > pos[start:end, None], -torch.inf)
            columns[:, :, :end] += logits.softmax(-1).sum(2)
        scores.append(columns.mean(1))
        variances.append(columns.var(-1, unbiased=False).mean())
    return scores, torch.stack(variances).tolist()


def budgets(variances, length, fraction):
    # Project exp(-variance) * scale into the layer bounds at a fixed total budget.
    floor = min(length, 36)
    count = len(variances)
    target = min(count*length, max(count*floor, round(count*length*fraction)))
    if target in (count*floor, count*length):
        return [target//count]*count
    lo, hi = min(variances), max(variances) + math.log(length) + 1
    def allocation(scale):
        return [max(floor, math.exp(min(math.log(length), scale-v))) for v in variances]
    for _ in range(65):
        mid = (lo+hi)/2
        if sum(allocation(mid)) < target:
            lo = mid
        else:
            hi = mid
    real = allocation((lo+hi)/2)
    counts = [min(length, int(v)) for v in real]
    order = sorted((i for i in range(count) if counts[i]<length),
                   key=lambda i: real[i]-counts[i], reverse=True)
    for i in order[:target-sum(counts)]:
        counts[i] += 1
    assert sum(counts)==target
    return counts


def merge_layer(key, value, score, count):
    k, v = key[0], value[0]
    heads, length, dim = k.shape
    if count == length:
        return key, value
    start, recent = 4, 32
    index = score[:, start:length-recent].topk(count-start-recent, dim=1).indices + start
    pos = torch.arange(length,device=k.device).expand(heads,-1)
    keep = torch.cat((pos[:,:start],index.sort(1).values,pos[:,-recent:]),1)
    removed = torch.ones_like(pos,dtype=torch.bool).scatter_(1,keep,False)
    drop = pos[removed].reshape(heads,-1)
    def gather(t, index):
        return t.gather(1,index.unsqueeze(-1).expand(-1,-1,dim))
    retained_k, retained_v = gather(k,keep), gather(v,keep)
    bank = F.normalize(retained_k.float(),dim=-1).to(k.dtype).transpose(1,2)
    nearest, similarities = [], []
    for part in drop.split(256,dim=1):
        candidates = F.normalize(gather(k,part).float(),dim=-1).to(k.dtype)
        sim, idx = torch.bmm(candidates,bank).max(-1)
        nearest.append(idx)
        similarities.append(sim.float())
    sim, idx = torch.cat(similarities,1), torch.cat(nearest,1)
    weight = torch.where(sim >= sim.mean(1,keepdim=True),sim.exp(),0)
    denom = torch.full_like(score[:,:count],math.e).scatter_add_(1,idx,weight)
    def merge(base, original):
        summed = base.float()*math.e
        summed.scatter_add_(1,idx.unsqueeze(-1).expand(-1,-1,dim),
                            gather(original,drop).float()*weight.unsqueeze(-1))
        return (summed/denom.unsqueeze(-1)).to(base.dtype).unsqueeze(0)
    return merge(retained_k,k), merge(retained_v,v)


def select_cache(kv, scores, variances, fraction):
    sizes = budgets(variances,kv[0][0].size(2),fraction)
    return [merge_layer(k,v,s,n) for (k,v),s,n in zip(kv,scores,sizes,strict=True)]


def pack_bf16(pair):
    tensor = torch.stack(pair).contiguous()
    raw = memoryview(tensor.view(torch.uint8).cpu().numpy()).cast("B")
    packed = zlib.compress(raw,1)
    return (pair[0].size(2), torch.frombuffer(bytearray(packed),dtype=torch.uint8))


def unpack_bf16(block):
    length, packed = block
    raw = bytearray(zlib.decompress(memoryview(packed.cpu().numpy())))
    k,v = torch.frombuffer(raw,dtype=torch.bfloat16).to("cuda").reshape(2,1,8,length,128).unbind()
    return k,v


class KVCompressor:
    query_window = 0
    retention = 0.05

    def __init__(self, model, tokenizer):
        pass

    @torch.no_grad()
    def compress(self, kv, queries, info):
        scores, variances = attention_stats(kv,queries)
        return self.pack_selected(select_cache(kv,scores,variances,self.retention))

    def pack_selected(self, pairs):
        with ThreadPoolExecutor(max_workers=4) as pool:
            return list(pool.map(pack_bf16,pairs))

    def decompress(self, compressed):
        with ThreadPoolExecutor(max_workers=4) as pool:
            return list(pool.map(unpack_bf16,compressed))
