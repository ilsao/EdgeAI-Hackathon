import ctypes as ct
import numpy as np
"""Choose lower-error packed PuzzleKV coefficients page by page after RazorAttention."""
import struct
import zlib
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import torch
import torch.nn.functional as F


class Guarded:
    query_window = 32

    def __init__(self, model, tokenizer):
        assets = torch.load(Path(__file__).with_name("assets.pt"), weights_only=True, map_location="cpu")
        self.retrieval = assets["retrieval"].tolist()
        self.method = assets["method"]
        self.retention = assets["retention"]
        if "weights" in assets:
            self.weights = assets["weights"].tolist()
            self.scoring_heads = assets["heads"].tolist()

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

    def selected(self, kv, queries, lengths):
        result = []
        for layer, ((k, v), q, n) in enumerate(zip(kv, queries, lengths, strict=True)):
            if n < k.shape[2]:
                positions = select_positions(k, q[:, :, -32:], self.scoring_heads[layer], n)
                index = positions.unsqueeze(-1).expand(-1, -1, -1, k.shape[-1])
                k, v = k.gather(2, index), v.gather(2, index)
            result.append((k, v))
        return result

    def batches(self, lengths):
        # Compact lengths can coincide across layers even if their discarded spans differ.
        buckets = {}
        for retrieval in (False, True):
            for layer, n in enumerate(lengths):
                end = n - max(4000, n // 5)
                compact = not retrieval and end > 4
                width = n - end + 5 if compact else n
                for head, flag in enumerate(self.retrieval[layer]):
                    if flag == retrieval:
                        buckets.setdefault((retrieval, width), []).append((layer, head, end if compact else 0))
        for members in buckets.values():
            for i in range(0, len(members), 8):
                yield members[i:i+8]

    @torch.no_grad()
    def compress(self, kv, queries, info):
        lengths = self.budgets(kv[0][0].size(2), len(kv))
        selected = self.selected(kv, queries, lengths)
        packets = []
        dense_pairs, dense_queries = [], []
        with ThreadPoolExecutor(max_workers=6) as pool:
            for members in self.batches(lengths):
                pair = []
                for kind in (0, 1):
                    lanes = []
                    for layer, head, end in members:
                        x = selected[layer][kind][0, head]
                        if end:
                            mean = x[4:end].mean(0, keepdim=True, dtype=torch.float32).bfloat16()
                            x = torch.cat((x[:4], mean, x[end:]))
                        lanes.append(x)
                    lanes.extend(torch.zeros_like(lanes[0]) for _ in range(8-len(lanes)))
                    pair.append(torch.stack(lanes)[None])
                qs = [queries[layer][:, 4*head:4*head+4, -32:] for layer, head, _ in members]
                qs.extend(torch.zeros_like(qs[0]) for _ in range(8-len(qs)))
                query = torch.cat(qs, 1)
                if self.method == "dense_mix":
                    dense_pairs.append(pair)
                    dense_queries.append(query)
                    if len(dense_pairs) == 4:
                        packets.append(encode(full_pages(dense_pairs, dense_queries, "mix"), "mix", 6, 38, 2))
                        dense_pairs, dense_queries = [], []
                else:
                    packets.append(encode_factors(pair, query, self.method, pool))
            if dense_pairs:
                packets.append(encode(full_pages(dense_pairs, dense_queries, "mix"), "mix", 6, 38, 2))
        return lengths, packets

    @torch.no_grad()
    def decompress(self, compressed):
        lengths, packets = compressed
        result = [tuple(torch.empty(1, 8, n, 128, device="cuda", dtype=torch.bfloat16)
                        for _ in range(2)) for n in lengths]
        with ThreadPoolExecutor(max_workers=6) as pool:
            if self.method == "dense_mix":
                pairs = (pair for packet in packets for pair in decode(packet))
            else:
                pairs = (decode_factors(packet, self.method, pool) for packet in packets)
            for members, pair in zip(self.batches(lengths), pairs, strict=True):
                for lane, (layer, head, end) in enumerate(members):
                    for dest, source in zip(result[layer], pair, strict=True):
                        x = source[0, lane]
                        if end:
                            dest[0, head, :4] = x[:4]
                            dest[0, head, 4:end] = x[4]
                            dest[0, head, end:] = x[5:]
                        else:
                            dest[0, head].copy_(x)
        return result


def seal(tensor,pool):
    return tensor.contiguous().cpu()


def unseal(packet,dtype,pool):
    return packet.to(device="cuda",dtype=dtype)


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


def select_positions(key, query, heads, count):
    length = key.shape[2]
    recent = min(length, 8)
    tail = torch.arange(length - recent, length, device=key.device)
    groups = key.shape[1]
    if count <= recent:
        return tail[-count:].expand(1, groups, -1)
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
    prefix = score.topk(count - recent).indices.sort().values
    return torch.cat((prefix, tail.expand(1, groups, -1)), dim=-1)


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


def pack(lib, mode, layout, fields, pool):
    if mode=="zstd":
        keys=list(fields)
        chunks=[a.tobytes() for a in fields.values()]
        return layout,(keys,list(map(len,chunks)),lib.pack(b"".join(chunks),False))
    def encode(item):
        key,a = item
        # Model independently the affine parameters, code-byte offsets, bf16 byte planes,
        # and ranks of the channel permutation. Record the cost of every header.
        return key,[lib.pack(col.tobytes(),mode=="field_ans") for col in a.T]
    return layout,dict(pool.map(encode,fields.items()))


def unpack(lib, mode, payload, pool):
    layout, data = payload
    if mode=="zstd":
        keys,sizes,packet=data
        raw=memoryview(lib.unpack(packet,False))
        offset=0
        fields={}
        for key,size in zip(keys,sizes,strict=True):
            fields[key]=raw[offset:offset+size]
            offset+=size
        assert offset==len(raw)
    else:
        def decode(item):
            k,cols=item
            return k,memoryview(np.stack([np.frombuffer(lib.unpack(c,mode=="field_ans"),dtype=np.uint8)
                                          for c in cols],axis=1)).cast("B")
        fields=dict(pool.map(decode,data.items()))
    return layout,fields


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



class KVCompressor(Guarded):
    def __init__(self,model,tokenizer):
        super().__init__(model,tokenizer)
        self.native = Library()

    def compress(self,kv,queries,info):
        layout,fields = field_layout(*super().compress(kv,queries,info))
        with ThreadPoolExecutor(6) as pool:
            return pack(self.native,'field_zstd',layout,fields,pool)

    def decompress(self,packet):
        with ThreadPoolExecutor(6) as pool:
            layout,fields = unpack(self.native,'field_zstd',packet,pool)
        return super().decompress(restore_fields(layout,fields))
