# Each 128-channel vector uses four FP16 scales. Row costs include both K and V.
PRECISIONS = (2, 4, 8)
ROW_BYTES = (0, 80, 144, 272)


def scalar_code(x, bits):
    # Mid-rise two-bit quantization, mid-tread for four and eight bits.
    z = x.float().unflatten(-1, (4, 32))
    center = 1.5 if bits == 2 else (1 << (bits - 1)) - 1
    if bits == 2:
        step = z.square().mean(-1, True).sqrt()
    else:
        step = z.abs().amax(-1, True) / center
    for _ in range(2 if bits < 8 else 0):
        a = (z / step.clamp_min(1e-7) + center).round().clamp(0, 2**bits - 1) - center
        step = (a * z).sum(-1, True) / a.square().sum(-1, True).clamp_min(1)
    step = step.clamp(1e-7, 65504).half()
    codes = (z / step + center).round().clamp(0, 2**bits - 1).byte()
    approx = ((codes.float() - center) * step).flatten(-2).bfloat16()
    return approx, codes, step


def put_rows(x, bits):
    _, codes, scales = scalar_code(x, bits)
    codes = codes.unflatten(-1, (-1, 8 // bits))
    y = codes[..., 0]
    for j in range(1, 8 // bits):
        y = y | (codes[..., j] << (j * bits))
    return y.contiguous().cpu(), scales.cpu()


def get_rows(data, bits):
    codes, scales = data
    codes = codes.cuda()
    center = 1.5 if bits == 2 else (1 << (bits - 1)) - 1
    z = torch.stack([(codes >> j) & (2**bits - 1) for j in range(0, 8, bits)], -1)
    return ((z.flatten(-2).float() - center) * scales.cuda()).flatten(-2).bfloat16()


def price_rows(errors, budget, fixed):
    # For each head find the smallest price making the discrete choices fit.
    # Precision upgrades and extra rows draw from exactly the same byte pool.
    cost = errors.new_tensor(ROW_BYTES)
    allowed = [0, *([PRECISIONS.index(fixed) + 1] if fixed else [1, 2, 3])]
    e = errors[:, :, allowed]
    b = cost[allowed]
    scale = e.amax((1, 2), keepdim=True).clamp_min(1e-20)
    e = e / scale
    low = e.new_full((len(e), 1, 1), -70.0)
    high = torch.zeros_like(low)
    for _ in range(20):
        mid = (low + high) * 0.5
        pick = (e + mid.exp2() * b).argmin(-1)
        fits = (b[pick].sum(-1) <= budget)[:, None, None]
        low, high = torch.where(fits, low, mid), torch.where(fits, mid, high)
    pick = (e + high.exp2() * b).argmin(-1)
    return pick if not fixed else pick * allowed[1]


def distortion(k, v, obs, count):
    q, right, _, target = obs
    logits = (q @ k.transpose(1, 2)).float() / 128**0.5
    z = torch.logaddexp(logits.logsumexp(-1), right.logsumexp(-1))
    p = (logits - z.unsqueeze(-1)).exp()
    # Shortlist more locations than could fit even at the minimum rate.
    salience = p.amax(1) * v.float().square().mean(-1).sqrt().clamp_min(1e-7)
    idx = salience.topk(count, dim=1).indices
    sel = idx[:, :, None].expand(-1, -1, 128)
    key = k.gather(1, sel)
    value = v.gather(1, sel)
    loc = idx[:, None].expand(-1, p.size(1), -1)
    p = p.gather(2, loc)
    logits = logits.gather(2, loc)
    y, x = target.float(), value.float()
    # Exact isolated change of one attention response, including the change
    # in softmax denominator. Compute pairwise norms without a [H,Q,S,D] tensor.
    d = (x.square().sum(-1)[:, None] + y.square().sum(-1, True)
         - 2 * (y @ x.transpose(1, 2))).clamp_min(0)
    t = torch.arange(y.size(1), device=y.device) // 4
    w = (1 + t.float()).pow(-0.65)[None, :, None]
    errors = [(w * (p / (1 - p).clamp_min(1e-5)).square() * d).sum(1)]
    for bits in PRECISIONS:
        kq = scalar_code(key, bits)[0]
        dv = scalar_code(value, bits)[0].float() - x
        gain = ((q @ kq.transpose(1, 2)).float() / 128**0.5 - logits).clamp(-16, 16).exp()
        r = gain - 1
        cross = (x * dv).sum(-1)[:, None] - y @ dv.transpose(1, 2)
        norm = r.square() * d + gain.square() * dv.square().sum(-1)[:, None]
        norm = (norm + 2 * r * gain * cross).clamp_min(0)
        change = p / (1 + p * r).clamp_min(1e-5)
        errors.append((w * change.square() * norm).sum(1))
    return torch.stack(errors, -1), torch.stack((key, value), 2)


def sparse_encode(obj, kv, obs, n):
    width = obs[0][0].size(1) // 4
    budget = 144 * min(obj.sparse_rows, 8 + 3 * width)
    count = min(n - 1, budget // 80 + 24)
    scores, pairs = zip(*(distortion(k[0, :, :-1], v[0, :, :-1], sample, count)
                          for (k, v), sample in zip(kv, obs)))
    choices = price_rows(torch.cat(scores), budget, obj.sparse_bits)
    # One mandatory anchor only for heads with a degenerate response.
    empty = ~choices.any(1)
    choices[empty, 0] = 2
    rows = torch.cat(pairs)
    key, value = rows.unbind(2)
    approx = torch.zeros_like(key)
    for j, bits in enumerate(PRECISIONS, 1):
        m = choices == j
        approx[m] = scalar_code(key[m], bits)[0]
    q, right, suffix, y = [torch.cat(seq) for seq in zip(*obs)]
    a = (q @ approx.transpose(1, 2)).float() / 128**0.5
    a.masked_fill_(choices[:, None] == 0, -torch.inf)
    p = torch.cat([a, right], -1).softmax(-1)
    # Jointly refit the remaining values after rounding K and dropping rows.
    # The continuation competes for mass, but its own K,V are never serialized.
    target = y.float() - (p[:, :, count:].bfloat16() @ suffix).float()
    a = p[:, :, :count]
    t = torch.arange(a.size(1), device=a.device) // 4
    at = a.transpose(1, 2) * (1 + t.float()).pow(-0.65)
    ridge = 0.00002
    gram = at @ a + ridge * torch.eye(count, device=a.device)
    sol = torch.linalg.solve_ex(gram, at @ (target - a @ value.float()))[0]
    value = value.float() + sol.nan_to_num().clamp(-32, 32)
    # Additional high-precision components receive the rounding error from
    # lower precision rows. Only a tiny linear system per head is needed.
    result = []
    counts = []
    for j, bits in enumerate(PRECISIONS, 1):
        m = choices == j
        counts.append(m.sum(1))
        part = torch.stack((key[m].float(), value[m]), 1)
        data = put_rows(part, bits)
        result.append(data)
        if bits < 8:
            value[m] = get_rows(data, bits)[:, 1].float()
            adjustable = (choices > j).float()[:, None]
            u = at * adjustable.transpose(1, 2)
            gram = u @ (a * adjustable) + ridge * torch.eye(count, device=a.device)
            delta = torch.linalg.solve_ex(gram, u @ (target - a @ value))[0]
            value += delta.nan_to_num().clamp(-32, 32)
    # Last token is a regular cache entry on graders that do not replay it.
    last = torch.stack([torch.stack([k[0, :, -1], v[0, :, -1]], 1) for k, v in kv])
    return (n, torch.stack(counts, 1).short().cpu(), result, put_rows(last, 8)), None, True


def sparse_decode(wire):
    n, counts, data, last = wire
    # RoPE is already baked into the keys. The order of the visible prefix
    # does not affect attention. Left padding keeps the next position at n.
    dev = "cuda"
    counts = counts.to(device=dev, dtype=torch.long)
    start = n - 1 - counts.sum(1)
    keep = torch.arange(n, device=dev)[None] >= start[:, None]
    kv = torch.zeros((288, n, 2, 128), device=dev, dtype=torch.bfloat16)
    for j, bits in enumerate(PRECISIONS):
        rows = get_rows(data[j], bits)
        end = start + counts[:, j]
        pos = torch.arange(n, device=dev)[None]
        kv[(pos >= start[:, None]) & (pos < end[:, None])] = rows
        start = end
    kv[:, -1] = get_rows(last, 8).view(288, 2, 128)
    return [(p[:, :, 0].contiguous().unsqueeze(0), p[:, :, 1].contiguous().unsqueeze(0), m[None])
            for p, m in zip(kv.view(36, 8, n, 2, 128), keep.view(36, 8, n))]
