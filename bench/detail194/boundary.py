"""Lossless row-wise parametric code for the INT8 boundary residuals."""

import numpy as np
import torch


def edge_laws():
    # Symmetric wrapped residuals; a choice between thin and heavy tails.
    d = np.arange(256, dtype=np.float64)
    d = np.minimum(d, 256 - d)[None, :]
    scales = (2.0 ** (np.arange(-8, 32) / 4))[:, None]
    w = np.concatenate(
        [
            np.exp(-d / scales),
            np.exp(-0.5 * (d / scales) ** 2),
            (1 + (d / scales) ** 2) ** (-1.5),
            np.ones_like(d),
        ],
        axis=0,
    )
    probs = w / w.sum(1, keepdims=True)
    # Normalize with at least one ANS slot per possible signed byte.
    lo = np.zeros((len(w), 1))
    hi = np.full_like(lo, 4096.0)
    for _ in range(18):
        m = (lo + hi) / 2
        small = np.maximum(1, probs * m).sum(1, keepdims=True) <= 4096
        lo = np.where(small, m, lo)
        hi = np.where(small, hi, m)
    counts = np.maximum(1, probs * lo)
    freq = counts.astype(np.int64)
    left = 4096 - freq.sum(1, keepdims=True)
    rank = (freq - counts).argsort(axis=1, kind="stable").argsort(axis=1)
    return torch.from_numpy(freq + (rank < left))


def edge_encode(raw, pred, table):
    original = raw[:, :, :, 3:].reshape(-1, 128).cuda()
    diff = original - pred[:, :, :, 3:].reshape(-1, 128).cuda()
    data = torch.stack([original, diff], 1).byte().long()
    freq_table = table.cuda().int()
    hist = torch.zeros((*data.shape[:2], 256), device=data.device, dtype=torch.int32)
    hist.scatter_add_(2, data, torch.ones_like(data, dtype=torch.int32))
    score = hist.float() @ freq_table.float().log().T
    pick = score.flatten(1).argmax(-1)
    model = pick % len(table)
    symbol = data[torch.arange(len(data), device=data.device), pick // len(table)]
    start_table = freq_table.cumsum(1, dtype=torch.int32) - freq_table
    lanes = 1024
    freq = freq_table[model[:, None], symbol].view(-1, lanes).long()
    start = start_table[model[:, None], symbol].view(-1, lanes)
    state = torch.full((lanes,), 65536, device="cuda", dtype=torch.long)
    emitted = torch.empty_like(start)
    for j in range(len(start) - 1, -1, -1):
        f = freq[j]
        active = state >= (f << 20)
        emitted[j] = torch.where(active, state & 65535, -1)
        u = torch.where(active, state >> 16, state)
        quotient = torch.div(u, f, rounding_mode="floor")
        state = (quotient << 12) + u - quotient * f + start[j]
    words = emitted[emitted >= 0].short()
    return pick.byte().cpu(), state.int().cpu(), words.cpu()


def edge_decode(packed, pred, table, make_tables):
    pick, seed, words = packed
    model = pick.cuda().int()
    lanes = len(seed)
    base = ((model % len(table)) * 4096)[:, None].expand(-1, 128).reshape(-1, lanes)
    dec = make_tables(table)[1]
    steps = base.size(0)
    state = seed.cuda().long() & 4294967295
    stream = torch.nn.functional.pad(words.cuda().int() & 65535, (1, 1))
    at = torch.zeros((), device="cuda", dtype=torch.int32)
    decoded = torch.empty((steps, lanes), device="cuda", dtype=torch.uint8)
    for j in range(steps):
        m = state.int() & 4095
        entry = dec[base[j] + m]
        decoded[j] = entry.byte()
        u = (state >> 12) * ((entry >> 20) & 4095) + m - ((entry >> 8) & 4095)
        need = u < 65536
        rank = torch.cumsum(need, 0, dtype=torch.int32)
        loaded = stream[at + rank]
        state = torch.where(need, (u << 16) + loaded, u)
        at = at + rank[-1]

    v = decoded.flatten().view(-1, 128).to(torch.int8)
    which = model >= len(table)
    add = pred[:, :, :, 3:].reshape(-1, 128).cuda()
    return (v + which[:, None] * add).cpu().view(36, 2, 8, 5, 128)
