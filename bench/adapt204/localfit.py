"""Prefix-local reduced-rank regression for correcting the quantized KV."""

import torch
from compact import expand_fields, flatten_fields
from fd import size


def features204(g, x, pos, is_key):
    y = g["rotary"](x[0], pos, True) if is_key else x[0].float()
    avg = y[:, 4:-4].mean(1, True)
    scale = g["scale_head"](y)
    return ((y - avg) / scale).clamp(-5, 5), scale, y


def fit204(g, kv, layers, groups):
    n = groups.size(2)
    pos = torch.arange(n, device=groups.device)
    cov, cross, counts = [], [], []
    for j, (raw, rec) in enumerate(zip(kv, layers, strict=True)):
        mask = (groups[j] != 2)[:, :, None]
        for idx in (0, 1):
            x, scale, y = features204(g, rec[idx], pos, idx == 0)
            truth = (
                g["rotary"](raw[idx][0], pos, True) if idx == 0 else raw[idx][0].float()
            )
            err = ((truth - y) / scale).clamp(-4, 4)
            a = (x * mask).transpose(1, 2)
            cov.append(a @ x)
            cross.append(a @ err)
            counts.append(mask.sum(1))
    xx = torch.cat(cov)
    xy = torch.cat(cross)
    count = torch.cat(counts).float().clamp_min_(1)
    reg = (0.09 * count + 1)[:, :, None]
    sol, check = torch.linalg.solve_ex(xx + torch.eye(128, device=xy.device) * reg, xy)
    sol.masked_fill_(check[:, None, None] != 0, 0.0)
    c = xy.transpose(1, 2) @ sol
    c = (c + c.transpose(1, 2)) * 0.5
    # Extract directions of maximum recoverable error, independently for K and V.
    weights = []
    factors = []
    for i in range(16):
        row, gain, c = g["mode"](sol, c)
        weights.append(gain.clamp_min(0))
        factors.append(row)
    return torch.stack(factors, 1), torch.stack(weights, 1)


def encode204(g, terms, gain, space, values_only):
    indices = torch.arange(len(gain), device=gain.device)
    allow = (indices % 16 >= 8) if values_only else (indices >= 0)
    # 128 packed bytes per pair of INT4 directions and 4 bytes of scales.
    count = min((space - 4096) // 132, (288 if values_only else 576) * 16)
    if count <= 0:
        return None
    scores = gain.masked_fill(~allow[:, None], -1.0)
    pick = scores.flatten().topk(count, sorted=False).indices.sort().values
    mult = torch.bincount(pick // 16, minlength=576).byte().cpu()
    code, scales = g["quantize"](terms.flatten(0, 1)[pick].view(count, 2, 128))
    return mult, code, scales


def apply204(g, layers, groups, side, alpha):
    mult, code, scales = side
    z = code.cuda()
    factors = (
        torch.stack([z % 16, z // 16], -1).flatten(-2).float() - 7
    ) * scales.cuda()
    bounds = torch.nn.functional.pad(mult.cuda().long().cumsum(0), (1, 0))
    mat = torch.zeros(576, 128, 128, device=z.device)
    for i in range(16):
        idx = bounds[:-1] + i
        row = factors[idx.clamp_max(len(code) - 1)] * (idx < bounds[1:])[:, None, None]
        mat += row[:, 0, :, None] * row[:, 1, None, :]
    mat = mat.reshape(36, 2, 8, 128, 128)
    n = groups.size(2)
    pos = torch.arange(n, device=z.device)
    result = []
    for j, (k, v, m) in enumerate(layers):
        keep = (groups[j] != 2)[:, :, None]
        out = []
        for idx, x in enumerate((k, v)):
            src, scale, _ = features204(g, x, pos, idx == 0)
            delta = ((src.bfloat16() @ mat[j, idx].bfloat16()).float() * alpha).clamp(
                -0.6, 0.6
            )
            delta = delta * scale * keep
            if idx == 0:
                delta = g["rotary"](delta, pos)
            out.append((x.float() + delta).bfloat16())
        result.append((*out, m))
    return result


def variants(obj, kv, ids, data, wire, room, experiments, block=None):
    g = obj.finalize.__globals__
    if block is None:
        assert room <= 2560
        base=obj.recover(data)
        for name in experiments:
            yield name,base,size(flatten_fields((wire,None,False))),{"fits":0,"changed":0,"bytes":0}
        return
    assert room>2560
    mask = g["groups"](data)
    rec = g["apply"](obj.recover(data), block, 1.0)
    probes = g["future_queries"](obj, kv, ids)
    echoes = g["readbacks"](obj, kv, ids)
    pred = g["cross_layers"](obj, data, rec, g["transfer_weights"](obj.params))
    take = g["transfer_tests"](kv, rec, pred, probes, echoes)
    live = g["insert"](rec, pred, take)
    del pred, probes, echoes
    base = (g["record_choice"](wire, take), block, False)
    cost = size(flatten_fields(base))
    space = 1474560 * ids.numel() // 1754 - cost
    terms, gain = fit204(g, kv, live, mask)
    sides = {}
    for name in experiments:
        if name in ("spectrum", "consistent"):
            yield name, rec if name == "spectrum" else live, cost, {}
            continue
        value = name == "value"
        if value not in sides:
            side = encode204(g, terms, gain, space, value)
            assert side is not None
            packet = flatten_fields((*base, side))
            b = size(packet)
            decoded = expand_fields(packet)[3]
            assert all(torch.equal(a, y) for a, y in zip(decoded, side, strict=True))
            assert b * 1750 <= 1474560 * ids.numel()
            sides[value] = (decoded, b)
        side, b = sides[value]
        yield (
            name,
            apply204(g, live, mask, side, 0.5 if name == "half" else 1.0),
            b,
            {
                "fits": 1,
                "bytes": b - cost,
                "changed": int((side[0] > 0).sum()),
                "terms": len(side[1]),
            },
        )


def cached(obj, kv, ids, experiments, section):
    from base_store import load

    wire, block, room = load("1027631-203", section, ids)
    data = obj.inner_packet((wire, block, False))
    yield from variants(obj, kv, ids, data, wire, room, experiments, block)


def options(obj, kv, q, ids, names):
    yield from cached(obj, kv, ids, names, "novels")

