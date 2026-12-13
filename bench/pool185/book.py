"""Analysis-by-synthesis feedback on stored product codes. Development only."""

import sys
import zlib

import numpy as np
import torch
from pooldev import inner, reference, result, run
from study185 import fallback_weight


def improved(obj, core, kv, rec, strength, metric, level, which):
    params = obj.params
    g = obj.finalize.__globals__
    ((fields, side), extra), offset = core
    counts, edges, step, packed, kc, vc, gains = fields
    codes = [kc.cuda(), vc.cuda()]
    n = kv[0][0].size(2)
    bits = np.frombuffer(zlib.decompress(packed.numpy()), dtype=np.uint8)
    mask = torch.from_numpy(np.unpackbits(bits).reshape(288, n)).cuda()
    positions = mask.nonzero()[:, 1]
    gains = torch.frombuffer(
        bytearray(zlib.decompress(gains.numpy())), dtype=torch.uint8
    ).cuda()
    scales = [gains // 16, gains % 16]
    start = 0
    for i, sizes in enumerate(counts):
        for h, num in enumerate(sizes):
            if not num:
                continue
            sl = slice(start, start + num)
            pos = positions[sl]
            start += num
            for j, stream in enumerate(["keys", "values"]):
                if j not in which:
                    continue
                idx = h + 8 * j
                diff = kv[i][j][0, h, pos].float() - rec[i][j][0, h, pos].float()
                if not j:
                    diff = g["rotary"](diff, pos, True)
                delta = diff @ params["basis"][i, idx].float()
                prev = obj.coordinates(i, idx, obj.groups[j], codes[j][sl])
                gain = (
                    88 * torch.exp2(0.1 * scales[j][sl, None].float())
                ).round() / 96.0
                target = prev + strength * delta / gain
                scale = params["scale"][i, idx]
                raw = (target @ params["rotate"][i, idx].float()) / scale
                book = params[stream][i, h].float()
                a, _, c = book.shape
                if metric:
                    w = scale[: a * c].reshape(c, a).T[:, None, :].pow(metric)
                    key = book * w
                else:
                    key = book
                bias = (book * key).sum(-1)[:, None]
                x = raw[:, : a * c].reshape(-1, c, a).permute(2, 0, 1)
                code = (2 * (x @ key.transpose(1, 2)) - bias).argmax(-1).T.byte()
                if level:
                    proj = obj.coordinates(i, idx, obj.groups[j], code)
                    ratio = (target * proj).sum(-1) / (
                        proj.square().sum(-1).clamp_min(1.0e-10)
                    )
                    update = (ratio.clamp(0.5, 2.0) ** level) * gain[:, 0]
                    scales[j][sl] = (
                        (10 * (update * 96 / 88).log2()).round().clamp(0, 15).byte()
                    )
                codes[j][sl] = code
    gains = torch.frombuffer(
        bytearray(zlib.compress((16 * scales[0] + scales[1]).cpu().numpy(), 1)),
        dtype=torch.uint8,
    )
    fields = counts, edges, step, packed, codes[0].cpu(), codes[1].cpu(), gains
    return (((fields, side), extra), offset)


def variants(old, obj, kv, q, ids, row):
    g = obj.finalize.__globals__
    core, wire, rec, probe, score, count = inner(old, obj, kv, q, ids, row)
    ref, b = reference(obj, kv, wire, rec, score, count)
    yield "lift185", ref, b, {}
    del ref
    for name, st, met, level, which in [
        ("partial", 0.70, 2, 0, [0, 1]),
        ("angular", 1.0, 2, 0, [0, 1]),
        ("scaled", 1.0, 2, 0.4, [0, 1]),
        ("key", 1.0, 2, 0, [0]),
        ("value", 1.0, 2, 0, [1]),
    ]:
        data = improved(obj, core, kv, rec, st, met, level, which)
        wire = g["wire185"](obj, data)
        slots = fallback_weight(ids.numel(), wire)
        if not slots:
            ref, b = reference(obj, kv, g["wire185"](obj, core), rec, score, count)
            yield name, ref, b, {"slots": 0}
            del ref, wire, data
            continue
        out = obj.recover(data)
        score2 = g["pair_options"](out, kv, probe)["balanced"]
        ref, b = reference(obj, kv, wire, out, score2, slots)
        yield name, ref, b, {"slots": slots}
        del data, out, ref, wire


if __name__ == "__main__" and not result(sys.argv[1]).exists():
    run(sys.argv[1], int(sys.argv[2]), variants)
