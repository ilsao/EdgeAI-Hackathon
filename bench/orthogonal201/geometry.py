"""Small conditional gain tables for an existing cross-layer predictor."""

import zlib

import numpy as np
import torch
from compact import flatten_fields
from fd import size


def coefficients(g, obj, original, layers, proposal, enabled):
    # K is in a fixed coordinate system after undoing RoPE. Compute the
    # diagonal normal equations with a Fisher-weighted inner product.
    n = original[0][0].size(2)
    pos = torch.arange(n, device=original[0][0].device)
    rows = []
    for j, ((k, v), (kh, vh, _), (kp, vp, _)) in enumerate(
        zip(original, layers, proposal)
    ):
        basis = obj.params["basis"][j].float()
        inv = obj.params["rms"][j, :, None].float().clamp_min(1e-6).reciprocal()

        def project(key, value, kh=kh, vh=vh, basis=basis, inv=inv):
            x = torch.cat(
                [
                    g["deproject"](key[0].float() - kh[0].float(), pos),
                    value[0].float() - vh[0].float(),
                ]
            )
            return (x @ basis) * inv

        target = project(k, v)
        direction = project(kp, vp)
        a = direction.square().mean(-1)
        b = (target * direction).mean(-1)
        ref = target.square().mean(-1)
        # Limit the influence of isolated high-energy vectors when pooling.
        mass = (9.0 / ref.clamp_min(1e-8)).clamp_max(1.0)
        keep = enabled[j].repeat(2)[:, None]
        rows.append(
            torch.stack([a, b], 0).view(2, 2, 8, n) * (mass * keep).view(1, 2, 8, n)
        )
        del target, direction
    return torch.stack(rows, dim=2)


def tables(stats, kind):
    # Axes are equation, field (K/V), layer, head, time.
    n = stats.shape[-1]
    if kind == "axis":
        grouped = stats.mean(-1, keepdim=True)
    elif kind == "bands":
        width = (n + 15) // 16
        grouped = (
            torch.nn.functional.pad(stats, (0, 16 * width - n))
            .view(2, 2, 36, 8, 16, width)
            .mean(-1)
        )
    elif kind == "rows":
        grouped = stats.mean((2, 3), keepdim=True)
    else:
        raise ValueError(kind)
    x, y = grouped
    prior = x.mean((1, 2, 3), keepdim=True) * 0.08 + 1.0e-10
    q = (4 * (y + prior) / (x + prior)).round().clamp(0, 7).byte()
    return q


def store_codes(codes):
    # Three planes. The logical shape is determined by the mode and length.
    x = codes.contiguous().view(-1).cpu().numpy()
    raw = np.packbits(np.stack([x & 1, (x >> 1) & 1, x >> 2])).tobytes()
    payload = zlib.compress(raw, 1)
    return (
        (True, torch.frombuffer(bytearray(payload), dtype=torch.uint8))
        if len(payload) < len(raw)
        else (False, torch.frombuffer(bytearray(raw), dtype=torch.uint8))
    )


def load_codes(stream, kind, n):
    compressed, b = stream
    data = b.cpu().numpy()
    data = zlib.decompress(data) if compressed else data
    width = 1 if kind == "axis" else 16
    count = 2 * n if kind == "rows" else 576 * width
    u, v, w = np.unpackbits(
        np.frombuffer(data, dtype=np.uint8), count=3 * count
    ).reshape(3, count)
    codes = torch.from_numpy(u + 2 * v + 4 * w).cuda()
    return (
        codes.reshape(2, 1, 1, n) if kind == "rows" else codes.reshape(2, 36, 8, width)
    )


def scale_insert(layers, pred, active, kind, codes):
    n = layers[0][0].size(2)
    if kind == "bands":
        weight = codes.float().repeat_interleave((n + 15) // 16, dim=-1)[..., :n]
    else:
        weight = codes.float()
    weight = weight * 0.25 * active[None, :, :, None]
    out = []
    for j, ((k, v, m), (kp, vp, _)) in enumerate(zip(layers, pred)):
        a, b = weight[:, j, :, :, None].unbind(0)
        key = (k.float() + a * (kp.float() - k.float())).bfloat16()
        val = (v.float() + b * (vp.float() - v.float())).bfloat16()
        out.append((key, val, m))
    return out


def components(obj, kv, data, wire, block, experiments):
    g = obj.finalize.__globals__
    n = kv[0][0].size(2)
    rec = obj.recover(data)
    if block is None:
        for key in experiments:
            yield key, rec, size(flatten_fields((wire, block, False))), {}
        return
    rec = g["apply"](rec, block, 1.0)
    pred = g["cross_layers"](obj, data, rec, g["transfer_weights"](obj.params))
    _, active = g["read_choice"](wire)
    stats = coefficients(g, obj, kv, rec, pred, active)
    old = (wire, block, False)
    base = size(flatten_fields(old))
    limit = size(old)
    for kind in experiments:
        if kind == "spectrum":
            yield kind, rec, base, {}
            continue
        if kind == "consistent":
            yield kind, g["insert"](rec, pred, active), base, {}
            continue
        codes = tables(stats, kind)
        stream = store_codes(codes)
        decoded = load_codes(stream, kind, n)
        assert torch.equal(codes, decoded)
        cost = size(flatten_fields((*old, stream)))
        fits = cost <= limit
        info = {
            "bytes": cost - base,
            "room": limit - base,
            "fits": int(fits),
            "changed": float((codes != 4).float().mean()),
        }
        if not fits:
            yield kind, g["insert"](rec, pred, active), base, info
            continue
        yield kind, scale_insert(rec, pred, active, kind, decoded), cost, info


def options(obj, kv, q, ids, kinds):
    n = ids.numel()
    packet = obj.compress(kv, q, {"input_ids": ids, "context_length": n})
    if packet[2]:
        same = obj.decompress(packet)
        for key in kinds:
            yield key, same, size(flatten_fields(packet)), {}
        return
    data = obj.inner_packet(packet)
    yield from components(obj, kv, data, packet[0], packet[1], kinds)
