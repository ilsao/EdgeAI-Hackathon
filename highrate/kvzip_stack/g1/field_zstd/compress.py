from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack
from pathlib import Path
import math
import zlib
import numpy as np
import torch
import torch.nn.functional as F
from transformers import DynamicCache
import ctypes as ct

class KVCompressor:
    query_window = 32

    def __init__(self, model, tokenizer):
        a = torch.load(Path(__file__).with_name("assets.pt"), weights_only=True, map_location="cpu")
        self.model, self.tok = model, tokenizer
        self.retrieval = a["retrieval"].tolist()
        self.weights = a["weights"].tolist()
        self.scoring_heads = a["heads"].tolist()
        self.cfg = a["stack"]
        self.retention = self.cfg["keep"]
        self.lib = WireLibrary()

    def budgets(self, n, layers):
        if self.retention == 1:
            return [n] * layers
        floor = min(n, 8)
        target = max(layers * floor, round(layers * n * self.retention))
        counts = [floor] * layers
        active = list(range(layers))
        remaining = target - sum(counts)
        while remaining:
            total_weight = sum(self.weights[i] for i in active)
            shares = {i: remaining * self.weights[i] / total_weight for i in active}
            saturated = [i for i in active if shares[i] >= n - floor]
            if saturated:
                for i in saturated:
                    counts[i] = n
                    remaining -= n - floor
                active = [i for i in active if i not in saturated]
                continue
            for i in active:
                counts[i] += int(shares[i])
            order = sorted(active, key=lambda i: shares[i] % 1, reverse=True)
            for i in order[:target - sum(counts)]:
                counts[i] += 1
            break
        return counts

    @torch.inference_mode()
    def importance(self,kv,queries,info):
        n=kv[0][0].size(2)
        scores=torch.empty(len(kv),8,n,device="cuda")
        ids=torch.as_tensor(info["input_ids"],device="cuda").reshape(1,-1)
        assert ids.size(1)==n
        inst=self.tok.encode("\n\nRepeat the preceding passage exactly, starting here:\n",add_special_tokens=False)
        suffix=self.tok.encode("<|im_end|>\n<|im_start|>assistant\n",add_special_tokens=False)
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
                peak=scores.new_zeros(8,stop-start)
                positions=torch.arange(replay.size(1),device="cuda")
                for i in range(0,replay.size(1),128):
                    qq=q[:,:,i:i+128]
                    logits=(qq.flatten(1,2) @ local.transpose(1,2)).reshape(8,4,qq.size(2),-1).float()/128**.5
                    logits[...,end:].masked_fill_(positions[None,:]>positions[i:i+128,None],-torch.inf)
                    peak=torch.maximum(peak,logits.softmax(-1)[...,skip:end].amax((1,2)))
                scores[l,:,start:stop]=peak
            with ExitStack() as stack:
                for layer in self.model.model.layers:
                    handle=layer.self_attn.register_forward_hook(score_hook,with_kwargs=True)
                    stack.callback(handle.remove)
                self.model.model(input_ids=replay,past_key_values=cache,use_cache=True)
            del cache
        return scores

    def legacy_scores(self, kv, queries):
        return torch.stack([legacy_rank(k, q[:, :, -32:], self.scoring_heads[l])
                            for l, ((k, _), q) in enumerate(zip(kv, queries, strict=True))])

    def score(self, kv, queries, info):
        if self.cfg["selector"] == "legacy":
            return self.legacy_scores(kv, queries)
        return self.importance(kv, queries, info)

    def layout(self, n):
        if self.cfg["stage"] == "sequential":
            counts = self.budgets(n, len(self.weights))
            return [[self.sequential_count(count, head) for head in row]
                    for count, row in zip(counts, self.retrieval, strict=True)]
        middle = max(0, n - max(4000, n // 5) - 4)
        repeat = [middle if self.cfg["razor"] and not retrieval else 0
                  for row in self.retrieval for retrieval in row]
        capacity = [n - max(0, m-1) for m in repeat]
        counts = [min(cap, min(12, n) + int(m>0)) for cap,m in zip(capacity, repeat)]
        target = min(sum(capacity), max(sum(counts), round(len(counts)*n*self.retention)))
        remaining = target - sum(counts)
        active = [i for i in range(len(counts)) if counts[i]<capacity[i]]
        while remaining:
            mass = sum(self.weights[i//8] for i in active)
            shares = {i:remaining*self.weights[i//8]/mass for i in active}
            full = [i for i in active if shares[i]>=capacity[i]-counts[i]]
            if full:
                for i in full:
                    remaining -= capacity[i]-counts[i]
                    counts[i] = capacity[i]
                active = [i for i in active if counts[i]<capacity[i]]
            else:
                for i in active:
                    counts[i] += int(shares[i])
                for i in sorted(active, key=lambda i: shares[i]%1, reverse=True)[:target-sum(counts)]:
                    counts[i] += 1
                break
        return [list(zip(counts[i:i+8],repeat[i:i+8])) for i in range(0,len(counts),8)]

    @staticmethod
    def sequential_count(count, retrieval):
        middle = 0 if retrieval else max(0, count-max(4000,count//5)-4)
        return count-max(0,middle-1),middle

    def groups(self, rows):
        for retrieval in (False,True):
            buckets = {}
            for l,row in enumerate(rows):
                for h,(width,repeat) in enumerate(row):
                    if self.retrieval[l][h] == retrieval:
                        buckets.setdefault(width,[]).append((l,h,width,repeat))
            for members in buckets.values():
                for i in range(0,len(members),8):
                    yield members[i:i+8]

    @staticmethod
    def positions(score, start, count, tail):
        n = len(score)
        if count == n-start:
            return torch.arange(start,n,device=score.device)
        last = torch.arange(n-tail,n,device=score.device)
        if count<=tail:
            return last[-count:] if count else last[:0]
        body = score[start:n-tail].topk(count-tail, sorted=False).indices.sort().values + start
        return torch.cat((body,last))

    def indices(self, score, width, repeat):
        n = len(score)
        if self.cfg["stage"] == "sequential":
            count = width+max(0,repeat-1)
            return self.positions(score,0,count,min(n,8))
        if n<=12:
            return torch.arange(n,device=score.device)
        start = 4+repeat
        return torch.cat((torch.arange(4,device=score.device),
                          self.positions(score,start,width-4-int(repeat>0),8)))

    def head_pair(self, kv, scores, l, h, width, repeat):
        ix = self.indices(scores[l,h],width,repeat)
        pair = []
        for source in kv[l]:
            x = source[0,h]
            kept = x[ix]
            if repeat:
                if self.cfg["stage"] == "sequential":
                    background, tail = kept[4:4+repeat], kept[4+repeat:]
                else:
                    background, tail = x[4:4+repeat], kept[4:]
                kept = torch.cat((kept[:4],background.mean(0,keepdim=True,dtype=torch.float32).bfloat16(),tail))
            pair.append(kept)
        return pair

    def raw(self, kv, queries, scores):
        n = kv[0][0].size(2)
        rows = self.layout(n)
        packets = []
        for members in self.groups(rows):
            pairs = [self.head_pair(kv,scores,*member) for member in members]
            qs = [queries[l][0,4*h:4*h+4,-32:] for l,h,_,_ in members]
            # Fixed eight-lane geometry matches the historical factor codec.
            pairs.extend([[torch.zeros_like(t) for t in pairs[0]] for _ in range(8-len(pairs))])
            qs.extend([torch.zeros_like(qs[0]) for _ in range(8-len(qs))])
            pair = [torch.stack(stream)[None] for stream in zip(*pairs)]
            query = torch.cat(qs)[None]
            if self.cfg["pages"]:
                packet = encode_factors(pair,query,self.cfg["precision"],None)
            else:
                packet = encode_dense_pages(pair,query)
            packets.append(packet)
        return field_layout((n,rows),packets)

    def pack_fields(self, layout, fields):
        with ThreadPoolExecutor(6) as pool:
            return pack_wire(self.lib,self.cfg["wire"],layout,fields,pool)

    def unpack_fields(self, packet):
        with ThreadPoolExecutor(6) as pool:
            return unpack_wire(self.lib,self.cfg["wire"],packet,pool)

    @torch.inference_mode()
    def compress(self, kv, queries, info):
        return self.pack_fields(*self.raw(kv,queries,self.score(kv,queries,info)))

    @torch.inference_mode()
    def decompress(self, compressed):
        (n,rows),packets = restore_fields(*self.unpack_fields(compressed))
        result = []
        for row in rows:
            sizes = [w+max(0,r-1) for w,r in row]
            width = max(sizes)
            assert 0 < width <= n
            k = torch.zeros(1,8,width,128,device="cuda",dtype=torch.bfloat16)
            v = torch.zeros_like(k)
            if min(sizes)==width:
                result.append((k,v))
            else:
                mask = torch.arange(width,device="cuda")[None,:]<torch.tensor(sizes,device="cuda")[:,None]
                result.append((k,v,mask[None]))
        for members,packet in zip(self.groups(rows),packets,strict=True):
            pair = (decode_factors(packet,self.cfg["precision"],None) if self.cfg["pages"]
                    else decode_dense_pages(packet))
            for lane,(l,h,width,repeat) in enumerate(members):
                for dest,stream in zip(result[l][:2],pair,strict=True):
                    x = stream[0,lane]
                    if repeat:
                        dest[0,h,:4] = x[:4]
                        dest[0,h,4:4+repeat] = x[4]
                        dest[0,h,4+repeat:width+repeat-1] = x[5:]
                    else:
                        dest[0,h,:width] = x
        return result


def encode_dense_pages(pair, query):
    n = pair[0].size(2)
    first = min(n,32)
    end = max(first,(n//32-1)*32)
    streams = []
    for kind,x in enumerate(pair):
        fields = [seal(torch.cat((x[:,:,:first],x[:,:,end:]),2),None)]
        if end>first:
            pages = x[0,:,first:end].reshape(-1,32,128)
            order = None
            if kind==0:
                means = query.float().abs().reshape(8,4,-1,128).mean((1,2))
                ranges = pages.float().amax(1)-pages.float().amin(1)
                order = (means.repeat_interleave((end-first)//32,0)*(ranges/3)).argsort(dim=-1,descending=True,stable=True)
                fields.append(seal(order.byte(),None))
            fields.extend(seal(t,None) for t in right_streams(pages,kind,"factor_mix",order))
        streams.append(fields)
    return n,streams


def decode_dense_pages(packet):
    n,streams=packet
    pair=[]
    for kind,stream in enumerate(streams):
        edge=unseal(stream[0],torch.bfloat16,None)
        if len(stream)==1:
            pair.append(edge)
            continue
        if kind==0:
            order=stream[1].cuda().long()
            x=restore_right([t.cuda() for t in stream[2:]],0,"factor_mix",order)
        else:
            x=restore_rows(stream[1].cuda(),2).reshape(-1,32,128)
        body=x.reshape(1,8,-1,128)
        pair.append(torch.cat((edge[:,:,:32],body,edge[:,:,32:]),2))
    return pair


def legacy_rank(key, query, heads):
    length = key.shape[2]
    recent = min(length, 8)
    groups=key.shape[1]
    window = query.shape[2]
    query_groups = query.shape[1] // key.shape[1]
    # Each KV head serves four query heads. Give D's calibrated heads
    # additional weight, retaining a signal even for unrepresented groups.
    q = query.reshape(1, groups, query_groups, window, key.shape[-1])
    logits = q @ key.unsqueeze(2).transpose(-1, -2)
    weight = torch.ones(query.shape[1], device=key.device)
    weight[heads] = 4
    weight = weight.reshape(1, groups, query_groups, 1)
    logits = logits.float() * (key.shape[-1] ** -0.5)
    mask = torch.ones(window, window, dtype=torch.bool, device=key.device).triu(1)
    logits[..., -window:].masked_fill_(mask, -torch.inf)
    score = (logits.softmax(-1)[..., :-recent].sum(-2) * weight).sum(2)
    score = F.avg_pool1d(score, 5, stride=1, padding=2)
    return F.pad(score[0],(0,recent))

def seal(tensor,pool):
    return tensor.contiguous().cpu()

def unseal(packet,dtype,pool):
    return packet.to(device='cuda',dtype=dtype)

def fit_coefficients(decoded_t, pages):
    """Least-squares coefficients in the basis actually reconstructed by the decoder."""
    gram = decoded_t @ decoded_t.transpose(1, 2)
    rhs = decoded_t @ pages
    chol, info = torch.linalg.cholesky_ex(gram)
    if info.any():
        # Quantization could make a basis rank deficient. The pseudoinverse
        # also gives the minimum-norm least-squares solution in that case.
        return torch.linalg.pinv(decoded_t.transpose(1, 2)) @ pages
    return torch.cholesky_solve(rhs, chol)

def right_streams(right, kind, method, order):
    """Create per-page streams, including the affine scales of each candidate."""
    pages = right.size(0)
    if kind == 1:
        bits = 4 if method == "factor_int4" else 2
        return (quant_rows(right.reshape(pages, -1, 64), bits),)
    if method == "factor_int4":
        return (quant_rows(right.transpose(1, 2), 4),)
    channels = right.transpose(1, 2).gather(1, order[:, :, None].expand(-1, -1, right.size(1)))
    return (channels[:, :6], quant_rows(channels[:, 6:44], 4), quant_rows(channels[:, 44:], 2))

def restore_right(streams, kind, method, order):
    if kind == 1:
        bits = 4 if method == "factor_int4" else 2
        return restore_rows(streams[0], bits).reshape(-1, 14, 128)
    if method == "factor_int4":
        return restore_rows(streams[0], 4).transpose(1, 2)
    channels = torch.cat((streams[0], restore_rows(streams[1], 4), restore_rows(streams[2], 2)), 1)
    return torch.empty_like(channels).scatter_(1, order[:, :, None].expand_as(channels), channels).transpose(1, 2)

def reconstruct(left, right):
    return (left.float() @ right.float()).bfloat16()

def page_errors(pages, decoded_t, streams, kind, method, order):
    right = restore_right(streams, kind, method, order)
    decoded = reconstruct(decoded_t.transpose(1, 2), right)
    return (decoded.float() - pages).square().sum((1, 2), dtype=torch.float64)

def encode_factors(pair, query, method, pool):
    n = pair[0].size(2)
    start = min(n, 32)
    end = max(start, (n//32-1)*32)
    streams = []
    for kind, (x, rank) in enumerate(zip(pair, (16, 14), strict=True)):
        edge = seal(torch.cat((x[:, :, :start], x[:, :, end:]), 2), pool)
        if start == end:
            streams.append((edge,))
            continue
        pages = x[0, :, start:end].reshape(-1, 32, 128).float()
        _, vectors = torch.linalg.eigh(pages @ pages.transpose(1, 2))
        left_t = vectors[:, :, -rank:].transpose(1, 2)
        codes = quant_rows(left_t.bfloat16(), 4)
        decoded_t = restore_rows(codes, 4).float()
        left = seal(codes, pool)
        order = None
        parts = []
        if kind == 0 and method == "factor_mix":
            means = query.float().abs().reshape(8, 4, -1, 128).mean((1, 2))
            width = (end-start)//32
            ranges = pages.amax(1) - pages.amin(1)
            order = (means.repeat_interleave(width, dim=0) * (ranges/3)).argsort(dim=-1, descending=True, stable=True)
            parts.append(seal(order.byte(), pool))
        original = right_streams((left_t @ pages).bfloat16(), kind, method, order)
        refit = right_streams(fit_coefficients(decoded_t, pages).bfloat16(), kind, method, order)
        use_refit = (page_errors(pages, decoded_t, refit, kind, method, order)
                     < page_errors(pages, decoded_t, original, kind, method, order))
        for old, new in zip(original, refit, strict=True):
            chosen = torch.where(use_refit[:, None, None], new, old)
            if kind == 1:
                chosen = chosen.flatten(0, 1)  # Match the existing packed V stream format.
            parts.append(seal(chosen, pool))
        streams.append((edge, left, *parts))
    return n, streams

def decode_factors(packet, method, pool):
    n, streams = packet
    pair = []
    for kind, stream in enumerate(streams):
        edge = unseal(stream[0], torch.bfloat16, pool)
        if len(stream) == 1:
            pair.append(edge)
            continue
        left = restore_rows(unseal(stream[1], torch.uint8, pool), 4).transpose(1, 2)
        order = None
        if kind == 0 and method == "factor_mix":
            order = unseal(stream[2], torch.uint8, pool).long()
            parts = [unseal(stream[3], torch.bfloat16, pool), unseal(stream[4], torch.uint8, pool),
                     unseal(stream[5], torch.uint8, pool)]
        else:
            parts = [unseal(stream[2], torch.uint8, pool)]
        right = restore_right(parts, kind, method, order)
        body = reconstruct(left, right).reshape(1, 8, -1, 128)
        pair.append(torch.cat((edge[:, :, :32], body, edge[:, :, 32:]), 2))
    return pair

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

def field_layout(lengths, packets):
    # Every entry specifies its original shape, type width and semantic field.
    layout, fields = [], {}
    for n, streams in packets:
        layers = []
        for kind, stream in enumerate(streams):
            items = []
            for field,t in enumerate(stream):
                width = t.element_size()
                if width==1:
                    width = t.shape[-1]
                key = (kind,field,width)
                fields.setdefault(key,[]).append(t.contiguous().view(torch.uint8).numpy().reshape(-1,width))
                items.append((key,tuple(t.shape),t.element_size()))
            layers.append(items)
        layout.append((n,layers))
    return (lengths,layout), {k:np.concatenate(parts) for k,parts in fields.items()}

def restore_fields(layout, fields):
    lengths, layouts = layout
    offsets = dict.fromkeys(fields, 0)
    packets = []
    for n, streams in layouts:
        parts = []
        for stream in streams:
            tensors = []
            for key, shape, size in stream:
                start = offsets[key]
                stop = start + int(np.prod(shape))*size
                dtype = torch.bfloat16 if size == 2 else torch.uint8
                tensors.append(torch.frombuffer(bytearray(fields[key][start:stop]), dtype=dtype).reshape(shape))
                offsets[key] = stop
            parts.append(tensors)
        packets.append((n,parts))
    return lengths,packets

class DeflateLibrary:
    def pack(self,data,unused):
        compressed=zlib.compress(data,1)
        raw=len(compressed)>=len(data)
        return len(data),raw,torch.frombuffer(bytearray(data if raw else compressed),dtype=torch.uint8)

    def unpack(self,packet,unused):
        length,raw,payload=packet
        data=payload.numpy().tobytes()
        restored=data if raw else zlib.decompress(data)
        assert len(restored)==length
        return restored


def pack_wire(lib,mode,layout,fields,pool):
    if mode=="zstd":
        keys=list(fields)
        chunks=[fields[k].tobytes() for k in keys]
        return layout,(keys,list(map(len,chunks)),lib.pack(b"".join(chunks),False))
    def encode(item):
        k,values=item
        return k,[lib.pack(col.tobytes(),False) for col in values.T]
    return layout,dict(pool.map(encode,fields.items()))


def unpack_wire(lib,mode,payload,pool):
    layout,data=payload
    if mode=="zstd":
        keys,sizes,packet=data
        raw=memoryview(lib.unpack(packet,False))
        offset=0
        fields={}
        for k,size in zip(keys,sizes,strict=True):
            fields[k]=raw[offset:offset+size]
            offset+=size
        assert offset==len(raw)
    else:
        def decode(item):
            key,cols=item
            values=[np.frombuffer(lib.unpack(c,False),dtype=np.uint8) for c in cols]
            return key,memoryview(np.stack(values,axis=1)).cast("B")
        fields=dict(pool.map(decode,data.items()))
    return layout,fields


class Library:
    def __init__(self):
        self.z = ct.CDLL("libzstd.so.1")
        size, ptr = ct.c_size_t, ct.c_void_p
        for func, args, ret in (
            (self.z.ZSTD_compressBound,[size],size),
            (self.z.ZSTD_compress,[ptr,size,ptr,size,ct.c_int],size),
            (self.z.ZSTD_decompress,[ptr,size,ptr,size],size),
            (self.z.ZSTD_isError,[size],ct.c_uint)):
            func.argtypes,func.restype = args,ret

    def pack(self, data, ans):
        n = len(data)
        cap = self.z.ZSTD_compressBound(n)
        out = ct.create_string_buffer(cap)
        size = self.z.ZSTD_compress(out,cap,data,n,1)
        assert not self.z.ZSTD_isError(size)
        raw = size >= n
        stored = data if raw else out[:size]
        return n,raw,torch.frombuffer(bytearray(stored),dtype=torch.uint8)

    def unpack(self, packet, ans):
        n,raw,payload = packet
        data = payload.numpy().tobytes()
        if raw:
            assert len(data)==n
            return data
        out = ct.create_string_buffer(n)
        assert self.z.ZSTD_decompress(out,n,data,len(data))==n
        return out.raw

WireLibrary = Library
