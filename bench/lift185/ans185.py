import zlib

import torch


def pack_bytes(x):
    plain = x.contiguous().numpy().tobytes()
    h = zlib.compressobj(1, zlib.DEFLATED, 15, 8, zlib.Z_HUFFMAN_ONLY)
    data = h.compress(plain) + h.flush()
    if len(data) >= len(plain):
        return False, x
    return True, torch.frombuffer(bytearray(data), dtype=torch.uint8)


def unpack_bytes(pair, dtype, shape):
    coded, x = pair
    if not coded:
        return x
    return torch.frombuffer(bytearray(zlib.decompress(x.numpy())), dtype=dtype).view(
        shape
    )


def ans_tables(freq):
    # Low 12 bits store the start of an interval. The upper bits store its length.
    freq = freq.cuda().int().reshape(-1, 256)
    start = freq.cumsum(1, dtype=torch.int32) - freq
    enc = (freq << 12) + start
    symbols = torch.arange(256, device=freq.device, dtype=torch.int32)
    lookup = (enc << 8) | symbols[None]
    dec = torch.repeat_interleave(
        lookup.flatten(), freq.flatten(), output_size=freq.size(0) * 4096
    )
    return enc.flatten(), dec


def ans_rows(counts, lanes):
    widths = torch.tensor(counts, dtype=torch.int32).flatten()
    total = int(widths.sum())
    groups = torch.repeat_interleave(
        torch.arange(288, device="cuda", dtype=torch.int32),
        widths.cuda(),
        output_size=total,
    )
    chan = torch.arange(15, device="cuda", dtype=torch.int32)
    rows = (groups[:, None] * 15 + chan).flatten()
    pad = (-rows.numel()) % lanes
    if pad:
        rows = torch.nn.functional.pad(rows, (0, pad))
    return rows.view(-1, lanes), total, pad


def ans_encode(counts, k, v, gains, enc):
    # Each lane operates on its own unsigned 32-bit state in [2^16,2^32).
    # Split the flat stream into rounds. One renormalization emits at most one word.
    lanes = 4096
    rows, _, pad = ans_rows(counts, lanes)
    gain = torch.frombuffer(
        bytearray(zlib.decompress(gains.numpy())), dtype=torch.uint8
    )
    data = torch.cat([k, v, gain[:, None]], 1).flatten().cuda()
    if pad:
        data = torch.nn.functional.pad(data, (0, pad))
    entry = enc[rows * 256 + data.view_as(rows).int()]
    freq = (entry >> 12).long()
    start = entry & 4095
    state = torch.full((lanes,), 65536, device="cuda", dtype=torch.long)
    emitted = torch.empty_like(entry)
    for j in range(len(rows) - 1, -1, -1):
        f = freq[j]
        active = state >= (f << 20)
        emitted[j] = torch.where(active, state & 65535, -1)
        u = torch.where(active, state >> 16, state)
        quotient = torch.div(u, f, rounding_mode="floor")
        state = (quotient << 12) + u - quotient * f + start[j]
    words = emitted[emitted >= 0].short()
    return state.int().cpu(), words.cpu()


def ans_decode(counts, packed, dec):
    seed, words = packed
    rows, total, _ = ans_rows(counts, len(seed))
    base = rows * 4096
    state = seed.cuda().long() & 4294967295
    stream = torch.nn.functional.pad(words.cuda().int() & 65535, (1, 1))
    at = torch.zeros((), device="cuda", dtype=torch.int32)
    decoded = torch.empty(rows.shape, device="cuda", dtype=torch.uint8)
    for j in range(len(rows)):
        m = state.int() & 4095
        entry = dec[base[j] + m]
        decoded[j] = entry.byte()
        u = (state >> 12) * ((entry >> 20) & 4095) + m - ((entry >> 8) & 4095)
        need = u < 65536
        rank = torch.cumsum(need, 0, dtype=torch.int32)
        loaded = stream[at + rank]
        state = torch.where(need, (u << 16) + loaded, u)
        at = at + rank[-1]
    data = decoded.flatten()[: 15 * total].view(total, 15).cpu()
    k, v, g = data.split([8, 6, 1], dim=1)
    gains = torch.frombuffer(
        bytearray(zlib.compress(g.contiguous().numpy(), 1)), dtype=torch.uint8
    )
    return k.contiguous(), v.contiguous(), gains


def edge_encode(x, center):
    pieces = []
    for j in range(2):
        plain = x[:, j, :, :3].contiguous()
        diff = plain - center[:, j]
        raw = zlib.compress(diff.numpy(), 1)
        plain_code = pack_bytes(plain)
        if len(raw) < plain_code[1].nbytes:
            pieces.append((2, torch.frombuffer(bytearray(raw), dtype=torch.uint8)))
        else:
            pieces.append(plain_code)
    return pieces, pack_bytes(x[:, :, :, 3:].contiguous())


def edge_decode(e, center):
    head, tail = e
    x = []
    for j, pair in enumerate(head):
        t = unpack_bytes(pair, torch.int8, (36, 8, 3, 128))
        x.append(t + center[:, j] if pair[0] == 2 else t)
    rest = unpack_bytes(tail, torch.int8, (36, 2, 8, 5, 128))
    return torch.cat([torch.stack(x, dim=1), rest], 3)


def scale_encode(s, step, scale):
    flat = torch.cat([s.flatten(), step.flatten(), scale.flatten()])
    fields = flat.view(torch.uint8).view(-1, 2).T.contiguous().numpy()
    return torch.frombuffer(bytearray(zlib.compress(fields, 1)), dtype=torch.uint8)


def scale_decode(blob, n):
    planes = torch.frombuffer(
        bytearray(zlib.decompress(blob.numpy())), dtype=torch.uint8
    )
    flat = planes.view(2, -1).T.contiguous().view(torch.float16).flatten()
    s = 36 * 2 * 8 * 8
    return (
        flat[:s].view(36, 2, 8, 8, 1),
        flat[s : s + 4 * n].view(n, 4),
        flat[s + 4 * n :].view(-1, 2, 4, 1),
    )


def wire185(obj, packet):
    (((counts, edge, s, mask, k, v, g), (code, step)), (idx, detail, scale)), offset = (
        packet
    )
    gaps = torch.cat([idx[:1], idx[1:] - idx[:-1]])
    index = torch.frombuffer(
        bytearray(zlib.compress(gaps.numpy(), 1)), dtype=torch.uint8
    )
    ans = ans_encode(counts, k, v, g, obj.params["enc"])
    if sum(t.nbytes for t in ans) >= k.nbytes + v.nbytes + g.nbytes:
        ans = (k, v, g)
    edge_blob = edge_encode(edge, obj.params["center"])
    steps = scale_encode(s, step, scale)
    return (
        counts,
        edge_blob,
        mask,
        ans,
        steps,
        len(step),
        pack_bytes(code),
        index,
        pack_bytes(detail),
        offset,
    )


def unwire185(obj, wire):
    counts, edge_blob, mask, ans, steps, n, code, index, d, offset = wire
    edge = edge_decode(edge_blob, obj.params["center"])
    if len(ans) == 2:
        k, v, g = ans_decode(counts, ans, obj.params["dec"])
    else:
        k, v, g = ans
    s, step, scale = scale_decode(steps, n)
    idx = torch.frombuffer(
        bytearray(zlib.decompress(index.numpy())), dtype=torch.int32
    ).cumsum(0, dtype=torch.int32)
    detail = unpack_bytes(d, torch.uint8, (-1, 2, 4, 16))
    return (
        (
            (counts, edge, s, mask, k, v, g),
            (unpack_bytes(code, torch.uint8, (-1, 128)), step),
        ),
        (idx, detail, scale),
    ), offset
