"""Estimate a token's need for a PQ code by simulating reconstruction without a code."""

import sys

import torch
from panel176 import size
from pooldev import run
from study185 import fallback_weight


def unseen(obj, kv, side, probe):
    g = obj.finalize.__globals__
    pos = torch.arange(kv[0][0].size(2), device="cuda")

    def coarse():
        for i, (kp, vp) in enumerate(g["predicted"](obj, side)):
            mu = obj.params["mean"][i, :, None].float()
            k = (0.7 * kp + g["rotary"](mu[:8], pos)) * obj.params["adjust"][
                i, 0, 0, :, None, None
            ]
            v = (0.85 * vp + mu[8:]) * obj.params["adjust"][i, 1, 0, :, None, None]
            for x, y in zip([k, v], kv[i]):
                x[:, :4] = y[0, :, :4]
                x[:, -4:] = y[0, :, -4:]
            yield k[None].bfloat16(), v[None].bfloat16(), None

    err, peak, _ = g["pair_scores"](coarse(), kv, probe)
    return err, peak


def adjust_rank(x, y, a):
    z = x.float().clamp_min(0)
    v = y / y.mean(-1, True).clamp_min(1.0e-9)
    return z * (0.14 + v).clamp(0.14, 20.0).pow(a)


def variants(old, obj, kv, q, ids, row):
    g = obj.finalize.__globals__
    n = ids.numel()
    w = row["weight"]
    obj.importance = lambda *_: row["scores"].cuda()
    probe = g["future_queries"](obj, kv, ids)
    obs = g["measure"](obj, kv, ids, False)[1] if w else None
    orig, side, res = obj.prepare(kv, q, {"input_ids": ids})
    err, peak = unseen(obj, kv, side, probe)
    for name, direction, a in [
        ("lift185", err, 0.0),
        ("errm", err, 0.12),
        ("errh", err, 0.32),
        ("peak", peak, 0.25),
        ("mixture", (peak * err).sqrt(), 0.58),
    ]:
        x = adjust_rank(orig, direction, a) if a else orig
        for tight in [0, 1, 2]:
            core = obj.allocate(
                kv, x, side, res, row["peaks"].cuda(), row["budget"], w, tight
            )
            data = obj.finalize(kv, core, obs, w)
            dz = g["directions"](obj, kv, obj.recover(data), x)
            codes = g["normalized"](obj, side)
            data = g["replace"](data, g["lloyd"](codes + 0.35 * dz))
            wire = g["wire185"](obj, data)
            slots = fallback_weight(n, wire)
            if slots >= 3 or tight and slots:
                break
        assert slots > 0
        rec = obj.recover(data)
        score = g["pair_options"](rec, kv, probe)["balanced"]
        block = g["compact_pair"](rec, kv, score, slots)
        yield (
            name,
            g["compact_add"](rec, block),
            size((wire, block, False)),
            {"slots": slots},
        )
        del rec, core, data, wire, block


if __name__ == "__main__":
    run(sys.argv[1], int(sys.argv[2]), variants)
