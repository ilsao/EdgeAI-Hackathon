"""Send low-rank coordinates of measured residuals instead of relying on their prediction."""

import numpy as np
import torch
from compact import expand_fields, flatten_fields
from fd import size
from fusion import compact_block


def dictionary(obj):
    # Decode the fixed 80 directional vectors into an energy-normalized basis.
    g = obj.finalize.__globals__
    b = g["transfer_weights"](obj.params)[1].float()
    b = b / b.norm(dim=1, keepdim=True).clamp_min(1e-8)
    return b.reshape(80, 36, 16, 128).permute(1, 2, 0, 3).contiguous()


def estimate(obj, kv, layers, group, book):
    g = obj.finalize.__globals__
    n = group.size(2)
    pos = torch.arange(n, device=group.device)
    a = torch.zeros(2, n, 80, device=pos.device)
    partial = []
    for j, ((key, val), (k, v, _), basis) in enumerate(
        zip(kv, layers, book, strict=True)
    ):
        # The value correction acts in the same head-relative units as the original transfer.
        k0 = g["rotary"](k[0], pos, True)
        e = torch.cat(
            (
                (g["rotary"](key[0], pos, True) - k0) / g["scale_head"](k0),
                (val[0].float() - v[0].float()) / g["scale_head"](v[0]),
            )
        )
        x = e.clamp(-4, 4).bfloat16() @ basis.transpose(1, 2).bfloat16()
        w = group[j].repeat(2, 1)
        for h in range(2):
            a[h] += ((w == h)[:, :, None] * x.float()).sum(0)
        gram = basis @ basis.transpose(1, 2)
        partial.append(gram[:8] + gram[8:])
    return a, torch.cat(partial).flatten(1)


def solve_mask(a, grams, groups, c, d):
    # The mask is specific to each position. No transfer is fitted to protected rows.
    n = groups.size(2)
    w = groups.flatten(0, 1).T
    result = []
    eye = torch.eye(80, device=w.device)
    rhs = a[0] * c + a[1] * d
    for start in range(0, n, 1024):
        part = w[start : start + 1024]
        frac = (part == 0).float() * c + (part == 1).float() * d
        g = (frac @ grams).reshape(-1, 80, 80)
        penalty = 0.04 * g.diagonal(dim1=1, dim2=2).mean(1) + 0.002
        z, check = torch.linalg.solve_ex(
            g + penalty[:, None, None] * eye, rhs[start : start + 1024, :, None]
        )
        result.append(torch.where(check[:, None] == 0, z.squeeze(-1), 0.0))
    return torch.cat(result)


def compact_coordinates(x, bits):
    cap = (1 << (bits - 1)) - 1
    s = x.abs().amax(1, True).clamp_min(1e-5) / cap
    for _ in range(4):
        q = (x / s).round().clamp(-cap, cap)
        s = ((x * q).sum(1, True) / q.square().sum(1, True).clamp_min(1)).clamp_min(
            1e-6
        )
    s = s.half()
    code = ((x / s).round().clamp(-cap, cap) + cap).byte().cpu().numpy()
    data = np.packbits(np.stack([(code >> j) & 1 for j in range(bits)], axis=1), axis=2)
    return torch.from_numpy(data), s.cpu()


def load_coordinates(pair):
    packed, s = pair
    v = np.unpackbits(packed.cpu().numpy(), axis=2)
    bits = v.shape[1]
    raw = sum((v[:, i] << i) for i in range(bits))
    return (torch.from_numpy(raw).cuda().float() - ((1 << (bits - 1)) - 1)) * s.cuda()


def predict(obj, layers, groups, book, name, codes):
    g = obj.finalize.__globals__
    n = groups.size(2)
    pos = torch.arange(n, device=groups.device)
    first = load_coordinates(codes[0]).bfloat16()
    second = load_coordinates(codes[1]).bfloat16() if len(codes) > 1 else None
    result = []
    for j, ((k, v, m), basis) in enumerate(zip(layers, book, strict=True)):
        z = basis.transpose(0, 1).reshape(80, -1).bfloat16()
        y = (first @ z).view(n, 16, 128).transpose(0, 1)
        kind = groups[j].repeat(2, 1)[:, :, None]
        if second is not None:
            other = (second @ z).view(n, 16, 128).transpose(0, 1)
            y = torch.where(kind == 1, other, y)
        use = kind == (0) if name == "missing" else kind != 2
        key, val = (y.float().clamp(-0.60, 0.60) * use).chunk(2, 0)
        dk = g["rotary"](key * g["scale_head"](g["rotary"](k[0], pos, True)), pos)
        dv = val * g["scale_head"](v[0])
        result.append(((k.float() + dk).bfloat16(), (v.float() + dv).bfloat16(), m))
    return result


def candidates(obj, kv, ids, data, wire, block, layers, probes, echoes, experiments):
    g = obj.finalize.__globals__
    group = g["groups"](data)
    book = dictionary(obj)
    base = size(flatten_fields((wire, block, False)))
    moments = estimate(obj, kv, layers, group, book)
    left = solve_mask(*moments, group, 1.0, 0.0)
    streams = {
        "missing": (compact_coordinates(left, 4),),
        "shared": (compact_coordinates(solve_mask(*moments, group, 1.0, 3.0), 4),),
        "split": (
            compact_coordinates(left, 3),
            compact_coordinates(solve_mask(*moments, group, 0.0, 1.0), 3),
        ),
    }
    del moments, left
    for name in experiments:
        if name == "spectrum":
            yield name, layers, base, {}
            continue
        if name == "consistent":
            pred = g["cross_layers"](
                obj, data, layers, g["transfer_weights"](obj.params)
            )
            select = g["transfer_tests"](kv, layers, pred, probes, echoes)
            yield name, g["insert"](layers, pred, select), base, {}
            del pred
            continue
        codes = streams[name]
        pred = predict(obj, layers, group, book, name, codes)
        select = g["transfer_tests"](kv, layers, pred, probes, echoes)
        packet = flatten_fields((g["record_choice"](wire, select), block, False, codes))
        cost = size(packet)
        check = expand_fields(packet)
        assert all(
            torch.equal(a, b)
            for xs, ys in zip(check[3], codes, strict=True)
            for a, b in zip(xs, ys, strict=True)
        )
        fits = cost * 1750 <= ids.numel() * 1474560
        if not fits:
            pred = g["cross_layers"](
                obj, data, layers, g["transfer_weights"](obj.params)
            )
            select = g["transfer_tests"](kv, layers, pred, probes, echoes)
            cost = base
        yield (
            name,
            g["insert"](layers, pred, select),
            cost,
            {"fits": int(fits), "changed": int(select.sum()), "bytes": cost - base},
        )
        del pred


def variants(obj, kv, ids, data, wire, room, experiments, block=None, cache=None):
    g = obj.finalize.__globals__
    from base_store import save

    rec = obj.recover(data)
    if room <= 2560:
        if cache:
            save(cache, ids, wire, None, room)
        for name in experiments:
            yield name, rec, size(flatten_fields((wire, None, False))), {}
        return
    probes = g["future_queries"](obj, kv, ids)
    echoes = g["readbacks"](obj, kv, ids)
    if block is None:
        cov = g["collect"](rec, kv, probes) + g["collect"](rec, kv, echoes)
        block = compact_block(g, cov, room)
    if cache:
        save(cache, ids, wire, block, room)
    rec = g["apply"](rec, block, 1.0)
    yield from candidates(
        obj, kv, ids, data, wire, block, rec, probes, echoes, experiments
    )


def options(obj, kv, q, ids, names):
    g = obj.finalize.__globals__
    n = ids.numel()
    packet = obj.compress(kv, q, {"input_ids": ids, "context_length": n})
    if packet[2]:
        same = obj.decompress(packet)
        for key in names:
            yield key, same, size(flatten_fields(packet)), {}
        return
    data = obj.inner_packet(packet)
    wire = g["read_choice"](packet[0])[0]
    plain = g["pack_exact"](obj, data, None)[0]
    room = 1474560 * n // 1854 - size((plain, None)) - 4864
    assert (room > 2560) == (packet[1] is not None)
    yield from variants(
        obj, kv, ids, data, wire, room, names, packet[1], cache="novels"
    )
