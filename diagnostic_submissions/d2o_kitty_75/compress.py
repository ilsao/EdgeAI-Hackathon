"""D2O prompt-stage codec for Qwen3 GQA, using all causal prefix queries."""
import struct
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


class KVCompressor:
    query_window = 0
    retention = 0.75

    def __init__(self, model, tokenizer):
        pass

    @torch.no_grad()
    def compress(self, kv, queries, info):
        scores, variances = attention_stats(kv,queries)
        return self.pack_selected(select_cache(kv,scores,variances,self.retention))

    def pack_selected(self, pairs):
        return [encode(full_pages(pairs[i:i+4], [None]*len(pairs[i:i+4]), "kitty"), "kitty", 0, 16, 2)
                for i in range(0,len(pairs),4)]

    def decompress(self, compressed):
        return [pair for block in compressed for pair in decode(block)]


def full_pages(kv, queries, method):
    lengths, tails, pages, query_means, valid, values = [], [], [], [], [], []
    for (key, value), q in zip(kv, queries, strict=True):
        k, v = key[0], value[0]
        length = k.size(1)
        n = max(0, length - 8)
        lengths.append(length)
        tails.append(torch.stack((k[:, n:], v[:, n:])))
        if not n:
            continue
        values.append(v[:, :n].reshape(-1, 64))
        prefix = k[:, :n]
        pad = (-n) % 64
        if pad:
            prefix = torch.cat((prefix, prefix[:, -1:].expand(-1, pad, -1)), dim=1)
        page = prefix.reshape(8, -1, 64, 128).transpose(2, 3)
        pages.append(page.reshape(-1, 128, 64))
        width = page.size(1)
        if method == "mix":
            mean = q[:, :, -32:].float().abs().reshape(8, 4, -1, 128).mean((1, 2))
            query_means.append(mean[:, None, :].expand(-1, width, -1).reshape(-1, 128))
        sizes = torch.full((8, width), 64, device=k.device)
        sizes[:, -1] = (n - 1) % 64 + 1
        valid.append(sizes.flatten())
    return (
        lengths, torch.cat([v.flatten() for v in tails]),
        torch.cat(pages) if pages else None,
        torch.cat(query_means) if query_means else None,
        torch.cat(valid) if valid else None,
        torch.cat(values) if values else None,
    )


def bits_pack(code, bits):
    out = code[..., :: 8 // bits].clone()
    for j in range(1, 8 // bits):
        out |= code[..., j :: 8 // bits] << (bits * j)
    return out


def bits_unpack(packed, bits):
    return torch.stack(
        [(packed >> (bits * j)) & ((1 << bits) - 1) for j in range(8 // bits)], -1
    ).flatten(-2)


def byte_rows(t):
    return t.contiguous().view(torch.uint8).reshape(*t.shape[:-1], -1)


def quant_rows(x, bits):
    low = x.amin(-1, keepdim=True).half()
    step = ((x.amax(-1, keepdim=True).float() - low.float()) / ((1 << bits) - 1)).half()
    code = (
        ((x.float() - low.float()) / step.float().clamp_min(1e-10))
        .round()
        .clamp_(0, (1 << bits) - 1)
        .byte()
    )
    return torch.cat((byte_rows(low), byte_rows(step), bits_pack(code, bits)), -1)


def restore_rows(rows, bits):
    # Clone scale slices to obtain aligned fp16 addresses even for narrow rows.
    low = rows[..., :2].contiguous().view(torch.float16).float()
    step = rows[..., 2:4].contiguous().view(torch.float16).float()
    return (low + bits_unpack(rows[..., 4:], bits).float() * step).bfloat16()


def zipped(t):
    return zlib.compress(
        memoryview(t.contiguous().view(torch.uint8).cpu().numpy()).cast("B"), 1
    )


def rank_pages(page, query, valid, method):
    if method == "kitty":
        mask = torch.arange(64, device=page.device) < valid[:, None]
        scores = (page.float().abs() * mask[:, None, :]).sum(-1) / valid[:, None]
    else:
        scores = query * ((page.amax(-1).float() - page.amin(-1).float()) / 3)
    return scores.argsort(dim=-1, descending=True, stable=True)


def key_streams(page, order, bits, start, end):
    # Rank pairs form independent DEFLATE streams across all pages and layers.
    x = page.gather(1, order[:, start:end, None].expand(-1, -1, 64))
    rows = byte_rows(x) if bits == 16 else quant_rows(x, bits)
    chunks = (
        rows.reshape(rows.shape[0], -1, 2, rows.shape[-1])
        .transpose(0, 1)
        .contiguous()
        .cpu()
        .numpy()
    )

    def compress_chunk(chunk):
        return zlib.compress(memoryview(chunk).cast("B"), 1)

    with ThreadPoolExecutor(max_workers=6) as pool:
        return list(pool.map(compress_chunk, chunks))


def header(lengths, bf, four, vbits, parts):
    return struct.pack(f"<4B{len(lengths)}I", bf, four, vbits, len(lengths), *lengths) + struct.pack(
        f"<{len(parts)}I", *(len(p) for p in parts)
    )


def encode(selected, method, bf, four, vbits):
    lengths, tail, page, q, valid, v = selected
    parts = [zipped(tail)]
    if page is not None:
        order = rank_pages(page, q, valid, method)
        parts.extend([zipped(order.byte()), zipped(quant_rows(v, vbits))])
        for bits, a, b in [(16, 0, bf), (4, bf, bf + four), (2, bf + four, 128)]:
            if b > a:
                parts.extend(key_streams(page, order, bits, a, b))
    data = bytearray(header(lengths, bf, four, vbits, parts))
    for part in parts:
        data.extend(part)
    return torch.frombuffer(data, dtype=torch.uint8)


def decode(payload):
    buf = memoryview(payload.cpu().numpy())
    bf, four, vbits, layers = struct.unpack_from("<4B", buf)
    lengths = struct.unpack_from(f"<{layers}I", buf, 4)
    header_size = 4 + 4 * layers
    page_counts = [8 * ((max(0, n - 8) + 63) // 64) for n in lengths]
    pages = sum(page_counts)
    count = 67 if pages else 1
    sizes = struct.unpack_from(f"<{count}I", buf, header_size)
    pos = header_size + 4 * count

    def take(size, dtype):
        nonlocal pos
        raw = bytearray(zlib.decompress(buf[pos : pos + size]))
        pos += size
        return torch.frombuffer(raw, dtype=dtype).to("cuda")

    tails = take(sizes[0], torch.bfloat16)
    if pages:
        order = take(sizes[1], torch.uint8).reshape(pages, 128).long()
        vals = restore_rows(
            take(sizes[2], torch.uint8).reshape(-1, 4 + 8 * vbits), vbits
        ).reshape(-1, 128)
        keys = torch.empty((pages, 128, 64), dtype=torch.bfloat16, device="cuda")
        for j in range(64):
            bits = 16 if 2 * j < bf else (4 if 2 * j < bf + four else 2)
            if bits == 16:
                restored = take(sizes[j + 3], torch.bfloat16).reshape(pages, 2, 64)
            else:
                restored = restore_rows(
                    take(sizes[j + 3], torch.uint8).reshape(pages, 2, -1), bits
                )
            keys.scatter_(
                1, order[:, 2 * j : 2 * j + 2, None].expand(-1, -1, 64), restored
            )
    assert pos == len(buf)
    ti = ki = vi = 0
    result = []
    for length, npages in zip(lengths, page_counts, strict=True):
        n = max(0, length - 8)
        ts = 2 * 8 * min(length, 8) * 128
        k, v = tails[ti : ti + ts].reshape(2, 1, 8, min(length, 8), 128).unbind(0)
        ti += ts
        if n:
            prefix = (
                keys[ki : ki + npages]
                .reshape(8, -1, 128, 64)
                .transpose(2, 3)
                .reshape(1, 8, -1, 128)
            )
            k = torch.cat((prefix[:, :, :n], k), 2)
            v = torch.cat((vals[vi : vi + 8 * n].reshape(1, 8, n, 128), v), 2)
            ki += npages
            vi += 8 * n
        result.append((k, v))
    return result
