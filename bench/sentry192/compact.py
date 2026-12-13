"""Four-bit fields with per-channel marginal rANS coding."""

import torch


def nibble_model(hist):
    # The two 4-bit marginal histograms avoid fitting a sparse joint table.
    # Quantize the 256-product distribution to small integers exactly.
    a, b = hist.cuda().long().unbind(1)
    w = ((a[:, :, None] + 1) * (b[:, None, :] + 1)).reshape(-1, 256)
    total = w.sum(1, keepdim=True)
    norm = w * 3840
    freq = norm // total + 1
    miss = 4096 - freq.sum(1, keepdim=True)
    order = (-(norm % total)).argsort(dim=1, stable=True).argsort(dim=1)
    return (freq + (order < miss)).int()


def nibble_encode(x, lanes=2048):
    d = x.flatten().view(-1, 128).cuda().long()
    count = torch.zeros(128, 2, 16, dtype=torch.int32, device=d.device)
    digits = torch.stack([d >> 4, d & 15], 2).permute(1, 2, 0)
    count.scatter_add_(2, digits, torch.ones_like(digits, dtype=torch.int32))
    hist = count.short().cpu()
    prob = nibble_model(hist)
    base = prob.cumsum(1, dtype=torch.int32) - prob
    pad = (-d.numel()) % lanes
    if pad:
        d = torch.nn.functional.pad(d, (0, 0, 0, pad // 128))
    freq = prob.gather(1, d.T).T.contiguous().view(-1, lanes).long()
    start = base.gather(1, d.T).T.contiguous().view(-1, lanes)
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
    return len(x), hist, state.int().cpu(), words.cpu()


def nibble_decode(pair, shape):
    count, hist, seed, words = pair
    lanes = len(seed)
    freq = nibble_model(hist)
    lookup = ((freq << 12) + freq.cumsum(1, dtype=torch.int32) - freq) << 8
    lookup = lookup | torch.arange(256, device=freq.device, dtype=torch.int32)[None]
    dec = torch.repeat_interleave(
        lookup.flatten(), freq.flatten(), output_size=128 * 4096
    )
    base = (torch.arange(lanes, device=freq.device, dtype=torch.int32) % 128) * 4096
    steps = (count * 128 + lanes - 1) // lanes
    state = seed.cuda().long() & 4294967295
    stream = torch.nn.functional.pad(words.cuda().int() & 65535, (1, 1))
    at = torch.zeros((), device="cuda", dtype=torch.int32)
    decoded = torch.empty((steps, lanes), device="cuda", dtype=torch.uint8)
    for j in range(steps):
        m = state.int() & 4095
        entry = dec[base + m]
        decoded[j] = entry.byte()
        u = (state >> 12) * ((entry >> 20) & 4095) + m - ((entry >> 8) & 4095)
        need = u < 65536
        rank = torch.cumsum(need, 0, dtype=torch.int32)
        loaded = stream[at + rank]
        state = torch.where(need, (u << 16) + loaded, u)
        at = at + rank[-1]

    return decoded.flatten()[: count * 128].view(shape).cpu()
