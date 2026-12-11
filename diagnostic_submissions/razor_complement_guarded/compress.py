"""Apply pruning only to Razor retrieval heads and preserve local-head compensation exactly."""
import zlib
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import torch
import torch.nn.functional as F


class KVCompressor:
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
        # Every layer has at least one local head in the frozen mask. Return padded widths.
        return [n] * layers

    def retrieval_lengths(self, n, layers):
        lengths = [[n]*8 for _ in range(layers)]
        heads = [(layer, head) for layer in range(layers) for head in range(8)
                 if self.retrieval[layer][head]]
        if not heads:
            return lengths
        capacity = max(0, n - 12)
        removals = min(capacity*len(heads), 8*layers*n-round(self.retention*8*layers*n))
        per_head, extra = divmod(removals, len(heads))
        for i, (layer, head) in enumerate(heads):
            lengths[layer][head] -= per_head + int(i < extra)
        return lengths

    def selected(self, kv, queries, counts):
        selected = []
        for layer, ((k, v), q, lengths) in enumerate(zip(kv, queries, counts, strict=True)):
            positions = {}
            for length in set(lengths):
                if length != k.shape[2]:
                    positions[length] = select_positions(k, q[:, :, -32:], self.scoring_heads[layer], length)
            layer_data = []
            for head, length in enumerate(lengths):
                if length in positions:
                    ix = positions[length][0, head]
                    layer_data.append((k[0,head].index_select(0, ix), v[0,head].index_select(0, ix)))
                else:
                    layer_data.append((k[0,head], v[0,head]))
            selected.append(layer_data)
        return selected

    def batches(self, lengths):
        # Compact lengths can coincide across layers even if their discarded spans differ.
        buckets = {}
        for retrieval in (False, True):
            for layer, head_counts in enumerate(lengths):
                for head, n in enumerate(head_counts):
                    end = n - max(4000, n // 5)
                    compact = not retrieval and end > 4
                    width = n - end + 5 if compact else n
                    if self.retrieval[layer][head] == retrieval:
                        buckets.setdefault((retrieval, width), []).append((layer, head, end if compact else 0))
        for members in buckets.values():
            for i in range(0, len(members), 8):
                yield members[i:i+8]

    @torch.no_grad()
    def compress(self, kv, queries, info):
        n = kv[0][0].size(2)
        lengths = self.retrieval_lengths(n, len(kv))
        selected = self.selected(kv, queries, lengths)
        packets = []
        with ThreadPoolExecutor(max_workers=6) as pool:
            for members in self.batches(lengths):
                pair = []
                for kind in (0, 1):
                    lanes = []
                    for layer, head, end in members:
                        x = selected[layer][head][kind]
                        if end:
                            mean = x[4:end].mean(0, keepdim=True, dtype=torch.float32).bfloat16()
                            x = torch.cat((x[:4], mean, x[end:]))
                        lanes.append(x)
                    lanes.extend(torch.zeros_like(lanes[0]) for _ in range(8-len(lanes)))
                    pair.append(torch.stack(lanes)[None])
                qs = [queries[layer][:, 4*head:4*head+4, -32:] for layer, head, _ in members]
                qs.extend(torch.zeros_like(qs[0]) for _ in range(8-len(qs)))
                query = torch.cat(qs, 1)
                packets.append(encode_factors(pair, query, self.method, pool))
        return n, len(kv), packets

    @torch.no_grad()
    def decompress(self, compressed):
        n, layers, packets = compressed
        lengths = self.retrieval_lengths(n, layers)
        result = [tuple(torch.zeros(1, 8, n, 128, device="cuda", dtype=torch.bfloat16)
                        for _ in range(2)) for _ in lengths]
        with ThreadPoolExecutor(max_workers=6) as pool:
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
                            dest[0, head, :len(x)].copy_(x)
        positions = torch.arange(n, device="cuda")
        output = []
        for (k,v), counts in zip(result, lengths, strict=True):
            if min(counts) == n:
                output.append((k, v))
            else:
                mask = positions < torch.tensor(counts, device="cuda")[:, None]
                output.append((k, v, mask[None]))
        return output


def seal(tensor, pool):
    raw = memoryview(tensor.contiguous().view(torch.uint8).cpu().numpy()).cast("B")
    chunks = [raw[i:i+(1<<20)] for i in range(0, len(raw), 1<<20)]
    pieces = list(pool.map(lambda x: zlib.compress(x, 1), chunks))
    payload = torch.frombuffer(bytearray(b"".join(pieces)), dtype=torch.uint8)
    return tuple(tensor.shape), [len(v) for v in pieces], payload


def unseal(packet, dtype, pool):
    shape, sizes, payload = packet
    buf = memoryview(payload.numpy())
    chunks, offset = [], 0
    for size in sizes:
        chunks.append(buf[offset:offset+size])
        offset += size
    raw = bytearray(b"".join(pool.map(zlib.decompress, chunks)))
    return torch.frombuffer(raw, dtype=dtype).reshape(shape).to("cuda")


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
    # Selection is only invoked when count < S and S > 12. Keep the original sinks.
    score[..., :4] = torch.inf
    prefix = score.topk(count - recent).indices.sort().values
    return torch.cat((prefix, tail.expand(1, groups, -1)), dim=-1)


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
