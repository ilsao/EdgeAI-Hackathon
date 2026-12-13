"""Round-trip the entire fit176 quantized representation, including direct residuals."""

import json
import sys
import zlib

import numpy as np
import torch
from accounting import paths, setup
from ans185 import ans_decode, ans_tables, scale_decode, unpack_bytes, wire185
from edgefit import HERE, f, folder
from panel176 import size
from trial176 import equal

rotary = None


def standardize_bytes(x):
    return torch.frombuffer(bytearray(x), dtype=torch.uint8)


def best_compress(x):
    # Compare raw, LZ and byte-Huffman coding on the same contiguous bytes.
    y = x.contiguous().numpy().tobytes()
    first = zlib.compress(y, 1)
    h = zlib.compressobj(1, zlib.DEFLATED, 15, 8, zlib.Z_HUFFMAN_ONLY)
    second = h.compress(y) + h.flush()
    best = first if len(first) < len(second) else second
    return (
        (True, standardize_bytes(best))
        if len(best) < len(y)
        else (False, standardize_bytes(y))
    )


def plain_bytes(y, dtype, shape):
    flag, arr = y
    if flag:
        arr = standardize_bytes(zlib.decompress(arr.numpy()))
    return arr.view(dtype).reshape(shape)


def boundary_prediction(pred, n, s):
    # Predict in pre-RoPE coordinates, then rotate to each actual position.
    # Evaluate on CPU using the same function in both processes.
    pos = torch.tensor([0, 1, 2, 3, n - 4, n - 3, n - 2, n - 1])
    x = pred.float().clone()
    x[:, 0] = rotary(x[:, 0], pos)
    return (x / s.float()).nan_to_num().round().clamp(-127, 127).to(torch.int8)


def boundary_pack(edge, center, pred, n, s):
    est = boundary_prediction(pred, n, s)
    sub = edge - est
    chunks = []
    for j in range(2):
        for start, end in [(0, 3), (3, 4), (4, 8)]:
            raw = edge[:, j, :, start:end]
            diff = raw - center[:, j] if not start else sub[:, j, :, start:end]
            # Compare per-layer blocks in a single compressed stream.
            a = best_compress(raw)
            b = best_compress(diff)
            chunks.append((True, b) if b[1].nbytes < a[1].nbytes else (False, a))
    return chunks


def boundary_unpack(chunks, center, pred, n, s):
    p = boundary_prediction(pred, n, s)
    p[:, :, :, :3] = center
    for j in range(2):
        for off, (start, end) in enumerate([(0, 3), (3, 4), (4, 8)]):
            use, blob = chunks[j * 3 + off]
            delta = plain_bytes(blob, torch.int8, (36, 8, end - start, 128))
            part = p[:, j, :, start:end]
            if use:
                part.add_(delta)
            else:
                part.copy_(delta)
    return p


def mask_tables(counts, n):
    # The number of selected positions is known to the decoder per head.
    p = np.asarray(counts, dtype=np.float64).reshape(288, 1) / n
    t = (
        np.unpackbits(np.arange(256, dtype=np.uint8).reshape(256, 1), axis=1)
        .sum(1)
        .astype(np.float64)
    )
    w = (p**t) * (1 - p) ** (8 - t)
    # Deterministic largest-remainder normalization of a byte model.
    weights = np.rint(w * 1.0e10).astype(np.int64)
    total = weights.sum(1, keepdims=True)
    norm = weights * 3840
    freq = norm // total + 1
    miss = 4096 - freq.sum(1, keepdims=True)
    order = (-(norm % total)).argsort(axis=1, kind="stable").argsort(axis=1)
    freq += order < miss
    return torch.from_numpy(freq)


def mask_encode(counts, n, mask):
    x = np.frombuffer(zlib.decompress(mask.numpy()), np.uint8)
    cols = np.packbits(np.unpackbits(x).reshape(288, n), axis=1)
    width = cols.shape[1]
    values = torch.from_numpy(cols).cuda().long()
    freq = mask_tables(counts, n).cuda().int()
    start = freq.cumsum(1, dtype=torch.int32) - freq
    lanes = 4
    pad = (-width) % lanes
    if pad:
        values = torch.nn.functional.pad(values, (0, pad))
    # Each head has four independent states, always using its own mass function.
    f = (
        freq.gather(1, values)
        .view(288, -1, lanes)
        .transpose(0, 1)
        .reshape(-1, 288 * lanes)
        .long()
    )
    st = start.gather(1, values).view(288, -1, lanes).transpose(0, 1).reshape_as(f)
    state = torch.full((288 * lanes,), 65536, device="cuda", dtype=torch.long)
    emit = torch.empty_like(st)
    for i in range(len(st) - 1, -1, -1):
        active = state >= (f[i] << 20)
        emit[i] = torch.where(active, state & 65535, -1)
        u = torch.where(active, state >> 16, state)
        t = torch.div(u, f[i], rounding_mode="floor")
        state = (t << 12) + u - t * f[i] + st[i]
    ans = state.int().cpu(), emit[emit >= 0].short().cpu()
    return ans if sum(z.nbytes for z in ans) < mask.nbytes else mask


def mask_decode(counts, n, mask):
    if isinstance(mask, torch.Tensor):
        return mask
    initial, words = mask
    state = initial.cuda().long() & 4294967295
    lanes = len(state) // 288
    stream = torch.nn.functional.pad(words.cuda().int() & 65535, (1, 1))
    dec = ans_tables(mask_tables(counts, n))[1]
    base = (
        torch.arange(288, device="cuda", dtype=torch.int32).repeat_interleave(lanes)
        * 4096
    )
    width = (n + 7) // 8
    out = torch.empty(
        ((width + lanes - 1) // lanes, len(state)), device="cuda", dtype=torch.uint8
    )
    at = torch.zeros((), device="cuda", dtype=torch.int32)
    for i in range(len(out)):
        m = state.int() & 4095
        entry = dec[base + m]
        out[i] = entry.byte()
        u = (state >> 12) * ((entry >> 20) & 4095) + m - ((entry >> 8) & 4095)
        need = u < 65536
        rank = torch.cumsum(need, 0, dtype=torch.int32)
        loaded = stream[at + rank]
        state = torch.where(need, (u << 16) + loaded, u)
        at = at + rank[-1]
    arr = out.view(-1, 288, lanes).transpose(0, 1).reshape(288, -1).cpu().numpy()
    raw = np.packbits(np.unpackbits(arr, axis=1)[:, :n])
    return standardize_bytes(zlib.compress(raw, 1))


def block_pack(block):
    if block is None:
        return None
    idx, code, scale = block
    s = scale.flatten().view(torch.uint8).view(-1, 2).T
    return idx, best_compress(code), best_compress(s)


def block_unpack(block):
    if block is None:
        return None
    idx, blob, side = block
    code = plain_bytes(blob, torch.uint8, (*idx.shape, 4, 16))
    s = (
        plain_bytes(side, torch.uint8, (2, -1))
        .T.contiguous()
        .flatten()
        .view(torch.float16)
    )
    return idx, code, s.reshape(*idx.shape, 4, 1)


def pack_exact(obj, inner, block):
    (((_num, edge, s, _m, _k, _v, _g), (_code, _step)), _detail), _off = inner
    counts, _edge, mask, ans, steps, n, side, index, d, offset = wire185(obj, inner)
    pred = boundary_pack(edge, obj.params["center"], obj.params["predictor"], n, s)
    mask = mask_encode(counts, n, mask)
    return (counts, pred, mask, ans, steps, n, side, index, d, offset), block_pack(
        block
    )


def unpack_exact(obj, packet):
    (counts, pred, mask, ans, steps, n, code, index, d, offset), block = packet
    if len(ans) == 2:
        k, v, g = ans_decode(counts, ans, obj.params["dec"])
    else:
        k, v, g = ans
    s, step, scale = scale_decode(steps, n)
    edge = boundary_unpack(pred, obj.params["center"], obj.params["predictor"], n, s)
    idx = (
        standardize_bytes(zlib.decompress(index.numpy()))
        .view(torch.int32)
        .cumsum(0, dtype=torch.int32)
    )
    detail = unpack_bytes(d, torch.uint8, (-1, 2, 4, 16))
    fields = counts, edge, s, mask_decode(counts, n, mask), k, v, g
    inner = (
        (
            (fields, (unpack_bytes(code, torch.uint8, (-1, 128)), step)),
            (idx, detail, scale),
        ),
        offset,
    )
    return inner, block_unpack(block)


def examine(job, name, num):
    global rotary
    torch.set_num_threads(4)
    old, obj, pred = setup(job)
    rotary = obj.quantize.__globals__["rotary"]
    obj.params["predictor"] = pred
    out = []
    for r in paths(num):
        packet = r["packet"]
        data = old.inner_packet(packet)
        block = packet[1]
        n = r["n"]
        t = f.seconds()
        coded = pack_exact(obj, data, block)
        enc = f.seconds() - t
        t = f.seconds()
        restored = unpack_exact(obj, coded)
        dec = f.seconds() - t
        assert equal(restored[0], data) and equal(restored[1], block)
        b = size(coded)
        before = size(packet)
        print(
            r["tag"],
            n,
            round(n * 147456 / b, 2),
            round(enc, 3),
            round(dec, 3),
            flush=True,
        )
        out.append(
            {
                "n": n,
                "tag": r["tag"],
                "bytes": b,
                "before": before,
                "enc": enc,
                "dec": dec,
                "equal": True,
            }
        )
    (folder() / f"{name}{f.shard}.json").write_text(json.dumps(out))


def report(job, name):
    rows = [
        r
        for j in range(16)
        for r in json.loads((folder(job) / f"{name}{j}.json").read_bytes())
    ]
    stats = {"job": job}
    for tag in ["race", "delayed", "prompt", "all"]:
        group = [r for r in rows if r["tag"] == tag or tag == "all"]
        raw = sum(r["n"] for r in group) * 147456
        ratios = [r["n"] * 147456 / r["bytes"] for r in group]
        stats[tag] = {
            "count": len(group),
            "original": raw / sum(r["before"] for r in group),
            "repacked": raw / sum(r["bytes"] for r in group),
            "min": min(ratios),
            "below185": sum(x < 185 for x in ratios),
            "identical": all(r["equal"] for r in group),
            "enc": sum(r["enc"] for r in group) / len(group),
            "dec": sum(r["dec"] for r in group) / len(group),
        }
    print(stats)
    (HERE / "results" / (name + ".json")).write_text(json.dumps(stats, indent=2) + "\n")


if __name__ == "__main__":
    if sys.argv[1] == "report":
        report(sys.argv[3], sys.argv[2])
    else:
        examine(sys.argv[1], sys.argv[2], int(sys.argv[3]))
