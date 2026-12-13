"""Peer residual propagation with an anonymized per-document grouping."""

import sys

import torch
from panel176 import size
from pooldev import inner, reference, run
from probe185 import groups


def labels_for(ids):
    # Send only a partition of positions into equivalence classes, ordered by first occurrence.
    codes = {}
    return torch.tensor(
        [codes.setdefault(x, len(codes)) for x in ids.flatten().tolist()],
        dtype=torch.int16,
    )


def peer_context(partition):
    idx = partition.cuda().long()
    order = idx.argsort(stable=True)
    lengths = torch.bincount(partition.int()).cuda()
    return idx, order, lengths


def pool(feature, ctx):
    idx, order, lengths = ctx
    values = feature.transpose(0, 1).index_select(0, order)
    total = torch.segment_reduce(values, "sum", lengths=lengths)
    return total.index_select(0, idx).transpose(0, 1) - feature


def features(obj, core, layers, ids):
    g = obj.finalize.__globals__
    mask = groups(core)
    mask[:, :, :4] = mask[:, :, -4:] = 0
    ctx = peer_context(ids)
    pos = torch.arange(len(ids), device="cuda")
    for i, z in enumerate(g["shared"](obj, core[0][0][1])):
        k, v, _ = layers[i]
        a = torch.cat((g["rotary"](k[0], pos, True), v[0].float()))
        sel = mask[i].repeat(2, 1)
        mu = obj.params["mean"][i, :, None].float()
        # Only peers whose packet contains a residual contribute.
        observed = (sel > 0).float().unsqueeze(2)
        innovation = (a - mu - z) * observed
        joint = pool(torch.cat((innovation, observed), -1), ctx)
        denom = joint[:, :, 128:]
        direction = joint[:, :, :128] / (denom + 0.5)
        direction[:, :4] = direction[:, -4:] = 0
        yield i, sel, direction


def fit_map(obj, core, layers, kv, ids):
    g = obj.finalize.__globals__
    pos = torch.arange(len(ids), device="cuda")
    coeff = []
    for i, sel, d in features(obj, core, layers, ids):
        a, b = kv[i]
        k, v, _ = layers[i]
        raw = torch.cat(
            [
                g["rotary"](a[0].float() - k[0].float(), pos, True),
                b[0].float() - v[0].float(),
            ]
        )
        proj = obj.params["basis"][i].float()
        y = raw @ proj
        x = d @ proj
        active = sel < 2
        hit = sel == 0
        mask = torch.stack([hit, active & ~hit], dim=-1)
        top = ((x * y).sum(-1, True) * mask).sum(1)
        sq = x.square().sum(-1, True)
        den = (sq * mask).sum(1) + sq.mean(1) * 15
        coeff.append((top / den.clamp_min(1.0e-6)).clamp(-0.3, 2.0))
    return torch.stack(coeff).half().cpu()


def propagate(obj, layers, core, part, params):
    g = obj.finalize.__globals__
    pos = torch.arange(len(part), device="cuda")
    for i, sel, d in features(obj, core, layers, part):
        a, b = params[i].cuda().float().unbind(1)
        weights = torch.where(
            sel == 0, a[:, None], torch.where(sel == 1, b[:, None], 0.0)
        )
        d *= weights[:, :, None]
        k, v, _ = layers[i]
        k[0] = (k[0].float() + g["rotary"](d[:8], pos)).bfloat16()
        v[0] = (v[0].float() + d[8:]).bfloat16()
    return layers


def variants(old, obj, kv, q, ids, row):
    g = obj.finalize.__globals__
    core, wire, rec, probe, score, count = inner(old, obj, kv, q, ids, row)
    ref, b = reference(obj, kv, wire, rec, score, count)
    yield "lift185", ref, b, {}
    del ref, probe
    part = labels_for(ids)
    coef = fit_map(obj, core, rec, kv, part)
    est = size((wire, part, coef))
    n = ids.numel()
    slots = max(1, min(40, (1474560 * n // 1852 - est - 3072) // (288 * 74)))
    block = g["compact_pair"](rec, kv, score, slots)
    for label, k, v, pq in [
        ("peer", 1, 1, 1),
        ("soft", 0.5, 0.5, 1),
        ("k", 1, 0, 1),
        ("v", 0, 1, 1),
        ("low", 1, 1, 0),
    ]:
        params = coef.clone()
        params[:, :8] *= k
        params[:, 8:] *= v
        params[:, :, 1] *= pq
        cand = propagate(
            obj, [(x.clone(), y.clone(), m) for x, y, m in rec], core, part, params
        )
        cand = g["compact_add"](cand, block)
        yield (
            label,
            cand,
            size((wire, part, params, block)),
            {
                "k": float(params[:, :8, 0].float().mean()),
                "v": float(params[:, 8:, 0].float().mean()),
            },
        )
        del cand


if __name__ == "__main__":
    run(sys.argv[1], int(sys.argv[2]), variants)
