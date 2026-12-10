"""Compare three-bit and four-bit groupwise quantization at fixed D calibration."""

import torch
import torch.nn.functional as F


def pack3(x):
    low = x.amin(-1, keepdim=True).half()
    step = ((x.amax(-1, keepdim=True).float() - low.float()) / 7).half()
    codes = (
        ((x.float() - low.float()) / step.float().clamp_min(1e-10))
        .round()
        .clamp_(0, 7)
        .byte()
    )
    a, b, c, d, e, f, g, h = codes.unflatten(-1, (-1, 8)).unbind(-1)
    packed = torch.stack(
        (
            a | (b << 3) | (c << 6),
            (c >> 2) | (d << 1) | (e << 4) | (f << 7),
            (f >> 1) | (g << 2) | (h << 5),
        ),
        dim=-1,
    )
    return packed.flatten(-2), low, step


def unpack3(group):
    packed, low, step = group
    u, v, w = packed.unflatten(-1, (-1, 3)).unbind(-1)
    code = (
        torch.stack(
            (
                u,
                u >> 3,
                (u >> 6) | (v << 2),
                v >> 1,
                v >> 4,
                (v >> 7) | (w << 1),
                w >> 2,
                w >> 5,
            ),
            dim=-1,
        )
        & 7
    )
    return (low.float() + code.flatten(-2).float() * step.float()).bfloat16()


def encode_layer(k, v):
    n = max(k.shape[2] - 8, 0)
    tail = k[:, :, n:].clone(), v[:, :, n:].clone()
    if not n:
        return n, None, None, tail
    series = k[:, :, :n].transpose(2, 3)
    if pad := (-n) % 64:
        series = torch.cat(
            (series, series[..., -1:].expand(*series.shape[:-1], pad)), -1
        )
    packed, low, step = pack3(series.unflatten(-1, (-1, 64)))
    key = packed.flatten(-2)[..., : (3 * n + 7) // 8].contiguous(), low, step
    return n, key, pack3(v[:, :, :n].unflatten(-1, (-1, 64))), tail


def decompress(layers):
    restored = []
    for n, key, value, tail in layers:
        if not n:
            restored.append(tail)
            continue
        packed, low, step = key
        packed = F.pad(packed, (0, -packed.size(-1) % 24)).unflatten(-1, (-1, 24))
        k = unpack3((packed, low, step)).flatten(-2)[..., :n].transpose(2, 3)
        v = unpack3(value).flatten(-2)
        restored.append((torch.cat((k, tail[0]), 2), torch.cat((v, tail[1]), 2)))
    return restored


def make_int3(codec, root, model, tokenizer):
    from frontier_codecs import make_frontier

    # Check tails, non-byte-aligned key lengths and complete groups against an
    # independent floating-point reference before measuring the packed format.
    for n in (0, 1, 2, 3, 7, 63, 64, 65):
        x = (
            ((torch.arange((n + 8) * 128, device="cuda") % 113) / 17)
            .bfloat16()
            .reshape(1, 1, -1, 128)
        )
        key, value = decompress([encode_layer(x, x)])[0]
        assert torch.equal(key[..., n:, :], x[..., n:, :]) and torch.equal(
            value[..., n:, :], x[..., n:, :]
        )
        for source, output in [
            (x[:, :, :n].transpose(-1, -2), key[:, :, :n].transpose(-1, -2)),
            (x[:, :, :n], value[:, :, :n]),
        ]:
            for segment, decoded in zip(
                source.split(64, -1), output.split(64, -1), strict=True
            ):
                if not segment.numel():
                    continue
                low = segment.amin(-1, keepdim=True).half()
                step = (
                    (segment.amax(-1, keepdim=True).float() - low.float()) / 7
                ).half()
                codes = (
                    ((segment.float() - low.float()) / step.float().clamp_min(1e-10))
                    .round()
                    .clamp(0, 7)
                )
                assert torch.equal(
                    decoded, (low.float() + codes * step.float()).bfloat16()
                )
    controls = make_frontier(codec, root, model, tokenizer)
    # Original selector and 32-query per-KV-group selector at two byte budgets.
    trials = {}
    for name, original, fraction in [
        ("Q63", "D05", 0.063),
        ("Q80", "D08", 0.08),
        ("H50", "G05", 0.05),
        ("H63", "G04", 0.063),
    ]:
        obj = controls[original]
        obj.fraction = fraction
        obj.encode_layer = encode_layer
        obj.decompress = decompress
        trials[name] = obj
    # Spend the reversible wrapper's savings on additional retained positions.
    for name, base_name in (("D55", "D12"), ("W55", "W05")):
        extra = controls[base_name]
        extra.fraction = 0.055
        trials[name] = extra
    return trials
