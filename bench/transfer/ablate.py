"""Use only for synthetic ablations, not a submission."""

import torch


def mix(obj, kv, mask, method, shared, info):
    sizes = mask.sum(-1).tolist()
    if method == "fullpq":
        mask = torch.ones_like(mask)
        mask[:, :, :4] = False
        mask[:, :, -4:] = False
        obj.select = lambda *_: mask
        return obj.pack(kv, shared, info)
    if method == "exact":
        return extract(kv, mask, sizes)
    packet = obj.pack(kv, shared, info)
    layers = obj.decompress(packet)
    exact = extract(kv, mask, sizes)
    return [
        (af if method == "ek" else aq, bq if method == "ek" else bf, m)
        for (af, bf, m), (aq, bq, _) in zip(exact, layers)
    ]


def extract(kv, mask, sizes):
    mask[:, :, :4] = True
    mask[:, :, -4:] = True
    out = []
    for (k, v), keep, ss in zip(kv, mask, sizes):
        w = max(ss) + 8
        visible = (
            torch.arange(w, device=k.device)[None]
            < torch.tensor(ss, device=k.device)[:, None] + 8
        )
        x, y = [
            torch.zeros(1, 8, w, 128, device=k.device, dtype=k.dtype) for i in range(2)
        ]
        x[0, visible], y[0, visible] = k[0, keep], v[0, keep]
        out.append((x, y, visible[None]))
    return out
