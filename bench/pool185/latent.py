"""Does refitting the shared code to high importance heads recover lost context?"""

import sys

import torch
from panel176 import size
from pooldev import inner, reference, run
from study185 import fallback_weight


def weighted(obj, kv, restored, weight):
    g = obj.finalize.__globals__
    n = kv[0][0].size(2)
    pos = torch.arange(n, device="cuda")
    num = torch.zeros(n, obj.dim, device="cuda")
    denom = torch.zeros_like(num)
    for i, ((k, v), (kh, vh, _)) in enumerate(zip(kv, restored)):
        raw = torch.cat(
            [
                g["deproject"](k[0].float() - kh[0].float(), pos),
                v[0].float() - vh[0].float(),
            ]
        )
        err = (raw @ obj.params["basis"][i].float()) / obj.params["rms"][i, :, None]
        mag = err.square().mean(-1).sqrt().clamp_min(1.0e-4)
        err = err * (3.0 / mag).clamp_max(1.0)[:, :, None]
        m = obj.params["map"][i]
        diag = m.float().square().view(16, 128, -1).sum(1)
        w = weight[i].repeat(2, 1)
        a = (err * w[:, :, None]).transpose(0, 1).reshape(n, -1)
        num += (a.bfloat16() @ m).float()
        denom += w.T.contiguous() @ diag
    dz = num / denom.clamp_min(0.03) / obj.params["sigma"]
    dz[:4] = 0
    dz[-4:] = 0
    return dz.clamp(-2, 2)


def variants(old, obj, kv, q, ids, row):
    g = obj.finalize.__globals__
    core, wire, rec, probe, score, count = inner(old, obj, kv, q, ids, row)
    ref, b = reference(obj, kv, wire, rec, score, count)
    yield "lift185", ref, b, {}
    del ref
    x = obj.select(row["scores"].cuda(), 0.5).float().clamp_min(0)
    y = score.float()
    raw = g["normalized"](obj, core[0][0][1])
    for name, w, exponent, rate in [
        ("uni", x, 0, 0.4),
        ("mid", x, 0.5, 0.4),
        ("high", x, 1, 0.35),
        ("attention", y, 0.5, 0.35),
        ("mixed", (x * y).sqrt(), 0.75, 0.35),
    ]:
        w = (w / w.mean((0, 1), True).clamp_min(1e-10)).clamp(0.05, 60).pow(exponent)
        dz = weighted(obj, kv, rec, w)
        data = g["replace"](core, g["lloyd"](raw + rate * dz))
        wire = g["wire185"](obj, data)
        slots = fallback_weight(ids.numel(), wire)
        out = obj.recover(data)
        score2 = g["pair_options"](out, kv, probe)["balanced"]
        block = g["compact_pair"](out, kv, score2, slots)
        yield (
            name,
            g["compact_add"](out, block),
            size((wire, block, False)),
            {"slots": slots},
        )
        del data, out, block, wire


if __name__ == "__main__":
    run(sys.argv[1], int(sys.argv[2]), variants)
