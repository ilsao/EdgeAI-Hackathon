"""Binary rANS for fixed row/column sums. All per-prefix hints are transmitted."""

import zlib

import numpy as np
import torch


def mask_model(degrees, heights):
    # Quantized odds relative to the available fraction of the column.
    mult = degrees.astype(np.int64)[:, None]
    k = np.arange(289, dtype=np.int64)[None, :]
    left = (65535 - mult) * np.maximum(heights[:, None] - k, 0)
    right = mult * k
    total = np.maximum(left + right, 1)
    p = (4096 * right + total // 2) // total
    return np.where(
        k == 0, 0, np.where(k >= heights[:, None], 4096, p.clip(1, 4095))
    ).astype(np.int32)


def encode_bitmap(counts, n, mask, lanes=1024, order=1):
    rows = np.array(counts).reshape(-1)
    perm = (order * rows).argsort(kind="stable")
    x = np.unpackbits(np.frombuffer(zlib.decompress(mask.numpy()), np.uint8)).reshape(
        -1, n
    )[perm]
    heights = np.arange(len(perm), 0, -1, dtype=np.int64)
    remain = x[::-1].cumsum(0, dtype=np.int32)[::-1]
    index = remain + 289 * np.arange(len(perm), dtype=np.int32)[:, None]
    hist = np.bincount(index.ravel(), minlength=len(perm) * 289).reshape(len(perm), 289)
    positive = np.arange(289, dtype=np.float64)[None, :]
    negative = (heights[:, None] - positive).clip(min=0)
    lo = np.full(len(perm), 1, dtype=np.int64)
    hi = np.full(len(perm), 65534, dtype=np.int64)
    for _ in range(16):
        mid = (lo + hi) // 2
        w = mid[:, None] * positive
        p = w / (w + (65535 - mid[:, None]) * negative)
        choose = (p * hist).sum(1) >= rows[perm]
        hi = np.where(choose, mid, hi)
        lo = np.where(choose, lo, mid + 1)
    prob = mask_model(hi, heights).ravel()[index]
    freq = np.where(x > 0, prob, 4096 - prob)
    start = np.where(x > 0, 4096 - prob, 0)
    pad = (-n) % lanes
    freq = np.pad(freq, ((0, 0), (0, pad)), constant_values=4096).reshape(-1, lanes)
    start = np.pad(start, ((0, 0), (0, pad))).reshape(-1, lanes)
    state = np.full(lanes, 65536, dtype=np.int64)
    stream = np.empty_like(freq, dtype=np.int32)
    for j in range(len(freq) - 1, -1, -1):
        f = freq[j].astype(np.int64)
        emit = state >= (f << 20)
        stream[j] = np.where(emit, state & 65535, -1)
        u = np.where(emit, state >> 16, state)
        q = u // f
        state = (q << 12) + u - q * f + start[j]
    info = (
        np.concatenate([hi, remain[0]])
        .astype(np.uint16)
        .view(np.uint8)
        .reshape(-1, 2)
        .T.copy()
    )
    return (
        order,
        torch.frombuffer(bytearray(zlib.compress(info, 1)), dtype=torch.uint8),
        torch.from_numpy(state.astype(np.int32)),
        torch.from_numpy(stream[stream >= 0].astype(np.int16)),
    )


def decode_bitmap(counts, n, packet):
    order, meta, initial, words = packet
    rows = np.array(counts).reshape(-1)
    perm = (order * rows).argsort(kind="stable")
    height = np.arange(len(perm), 0, -1, dtype=np.int64)
    hints = (
        np.frombuffer(zlib.decompress(meta.numpy()), dtype=np.uint8)
        .reshape(2, -1)
        .T.copy()
        .view(np.uint16)
        .flatten()
    )
    tables = mask_model(hints[: len(perm)], height)
    state = initial.numpy().astype(np.int64) & 4294967295
    lanes = len(state)
    remain = np.pad(hints[len(perm) :].astype(np.int32), (0, (-n) % lanes)).reshape(
        -1, lanes
    )
    out = np.empty((len(perm), *remain.shape), dtype=np.uint8)
    at = 0
    stream = words.numpy().astype(np.int32) & 65535
    for k, i in enumerate(perm):
        q = 4096 - tables[k, remain]
        for j, t in enumerate(q):
            m = state & 4095
            bit = m >= t
            out[i, j] = bit
            remain[j] -= bit
            f = np.where(bit, 4096 - t, t)
            u = (state >> 12) * f + m - t * bit
            need = u < 65536
            size = np.count_nonzero(need)
            u[need] = (u[need] << 16) + stream[at : at + size]
            at += size
            state = u
    assert at == len(stream) and (state == 65536).all() and not remain.any()
    bits = np.packbits(out.reshape(len(perm), -1)[:, :n])
    return torch.frombuffer(bytearray(zlib.compress(bits, 1)), dtype=torch.uint8)
