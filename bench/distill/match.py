"""Per-document replay calibration using the original attention as teacher."""

from contextlib import ExitStack

import torch


def observe(obj, kv, qs, info):
    collected = [[] for _ in kv]
    stride = max(8, kv[0][0].size(2) // 112)

    def hook(module, args, kw):
        h = kw["hidden_states"][:, ::stride]
        q = module.q_norm(module.q_proj(h).view(1, -1, 32, 128)).transpose(1, 2)
        co, si = kw["position_embeddings"]
        a, b = q.chunk(2, -1)
        q = q * co[:, None, ::stride] + torch.cat((-b, a), -1) * si[:, None, ::stride]
        collected[module.layer_idx].append(q[0].reshape(8, -1, 128))

    with ExitStack() as stack:
        for layer in obj.model.model.layers:
            handle = layer.self_attn.register_forward_pre_hook(hook, with_kwargs=True)
            stack.callback(handle.remove)
        scores = obj.importance(kv, qs, info)
    return scores, [torch.cat(xs, 1) for xs in collected]


def refine(obj, kv, packet, probe, mode):
    import zlib

    import numpy as np

    counts, edge, step, bits, kc, vc, kg, vg = packet
    mask = (
        torch.from_numpy(
            np.unpackbits(
                np.frombuffer(zlib.decompress(bits.numpy()), dtype=np.uint8)
            ).reshape(36, 8, -1)
        )
        .cuda()
        .bool()
    )
    restored = obj.decompress(packet)
    edge = edge.cuda().float() * step.cuda()
    kg = kg.cuda()
    vg = vg.cuda()
    offset = 0
    ka, va, ba = (float(x) for x in mode.split("_"))
    for i, ((k, v), (kh, vh, valid), q) in enumerate(zip(kv, restored, probe)):
        full = ((q @ k[0].transpose(1, 2)).float() / 128**0.5).softmax(-1)
        target = full.to(v.dtype) @ v[0]
        width = kh.size(2)
        middle = valid[0].clone()
        middle[:, :4] = False
        middle &= torch.arange(width, device="cuda")[None, :] < (
            valid[0].sum(-1, keepdim=True) - 4
        )
        original = kh[0].clone()
        original[middle] = k[0, mask[i]]
        selected = original.new_zeros((8, width, 1))
        span = slice(offset, offset + sum(counts[i]))
        if ka:
            # Fit per-row gains to high-attention directions, regularizing toward the norm correction.
            from transformers.models.qwen3.modeling_qwen3 import rotate_half

            pos = mask[i].nonzero()[:, 1]
            freq = pos.float()[:, None] * 1e6 ** (
                -torch.arange(0, 128, 2, device="cuda") / 128
            )
            freq = torch.cat((freq, freq), -1)
            mean = obj.params["mean"][i, :8, None].expand(-1, width, -1)[middle].float()
            center = torch.zeros_like(kh[0])
            center[middle] = (mean * freq.cos() + rotate_half(mean) * freq.sin()).to(
                kh.dtype
            )
            z = (q @ original.transpose(1, 2)).float() / 128**0.5
            shifted = (q @ kh[0].transpose(1, 2)).float() / 128**0.5
            deriv = (q @ (kh[0] - center).transpose(1, 2)).float() / 128**0.5
            w = z.masked_fill(~valid[0, :, None], -torch.inf).softmax(-1)
            w = (w / (w.mean(1, keepdim=True) + 1e-9)).sqrt() + 0.1
            factor = (
                (w * deriv * (z - shifted)).sum(1)
                / ((w * deriv.square()).sum(1) + 4 * w.sum(1))
            ).clamp(-0.35, 0.35)
            factor = 1 + ka * factor[middle]
            new = (kg[span] * factor).round().clamp(1, 255)
            ratio = new / kg[span].float()
            kh[0, middle] = (
                center[middle].float()
                + (kh[0, middle] - center[middle]).float() * ratio[:, None]
            ).to(kh.dtype)
            kg[span] = new.byte()
        atten = (
            ((q @ kh[0].transpose(1, 2)).float() / 128**0.5)
            .masked_fill(~valid[0, :, None], -torch.inf)
            .softmax(-1)
        )
        delta = target.float() - (atten.to(vh.dtype) @ vh[0]).float()
        if va:
            centered = vh[0].float() - obj.params["mean"][i, 8:, None].float()
            mass = atten.sum(1)
            grad = (atten.transpose(1, 2) @ delta * centered).sum(-1)
            denom = centered.square().sum(-1) * (mass + 0.025)
            adjustment = (grad / denom.clamp_min(1e-7)).clamp(-0.5, 0.5)
            factor = 1 + va * adjustment[middle]
            new = (vg[span] * factor).round().clamp(1, 255)
            selected[middle] = (new / vg[span].float() - 1)[:, None].to(vh.dtype)
            delta -= atten @ (centered * selected)
            vg[span] = new.byte()
        if ba:
            sink = atten[:, :, :4]
            system = sink.transpose(1, 2) @ sink + torch.eye(4, device="cuda") * (
                q.size(1) * 0.0025
            )
            addition = torch.linalg.solve(system, sink.transpose(1, 2) @ delta)
            edge[i, 1, :, :4] += ba * addition
        offset += sum(counts[i])
    step = (edge.abs().amax(-1, keepdim=True).clamp_min(1e-5) / 127).half()
    return (
        counts,
        (edge / step).round().clamp(-127, 127).to(torch.int8).cpu(),
        step.cpu(),
        bits,
        kc,
        vc,
        kg.cpu(),
        vg.cpu(),
    )
