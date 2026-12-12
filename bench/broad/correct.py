"""Estimate article-specific attention corrections from synthetic continuations."""

import zlib
from contextlib import ExitStack
from types import MethodType

import numpy as np
import torch
from transformers import DynamicCache


def measured(obj, kv, info):
    ids = torch.as_tensor(info["input_ids"], device="cuda").reshape(-1)
    n = ids.numel()
    starts = torch.linspace(18, n - 40, 8, device="cuda").long()
    samples = ids[starts[:, None] + torch.arange(28, device="cuda")]

    def tokens(text):
        return ids.new_tensor(obj.tok.encode(text, add_special_tokens=False))[
            None
        ].expand(len(starts), -1)

    probe = torch.cat(
        [
            tokens("\n\nQuote the part containing this phrase:\n"),
            samples[:, :12],
            tokens("<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n"),
            samples,
        ],
        1,
    )
    rows, width = probe.shape
    pos = torch.arange(rows * width, device="cuda")
    causal = (pos[:, None] >= pos[None]) & (pos[:, None] // width == pos[None] // width)
    mask = torch.nn.functional.pad(causal, (n, 0), value=True)[None, None]
    cache = DynamicCache.from_legacy_cache(kv)
    qq = []

    def observe(module, args, kw):
        h = kw["hidden_states"]
        q = module.q_norm(module.q_proj(h).view(1, -1, 32, 128)).transpose(1, 2)
        co, si = kw["position_embeddings"]
        a, b = q.chunk(2, -1)
        q = q * co[:, None] + torch.cat((-b, a), -1) * si[:, None]
        qq.append(q.reshape(8, 4, rows, width, 128)[:, :, :, 2::3].reshape(8, -1, 128))

    with ExitStack() as stack:
        for layer in obj.model.model.layers:
            handle = layer.self_attn.register_forward_pre_hook(
                observe, with_kwargs=True
            )
            stack.callback(handle.remove)
        obj.model.model(
            input_ids=probe.reshape(1, -1),
            past_key_values=cache,
            use_cache=True,
            position_ids=(n + pos % width)[None],
            attention_mask={"full_attention": mask},
        )
    for i, q in enumerate(qq):
        k = cache.layers[i].keys[0, :, n:]
        v = cache.layers[i].values[0, :, n:]
        rem = (q @ k.transpose(1, 2)).float() / 128**0.5
        rem.masked_fill_(
            ~causal.reshape(rows, width, -1)[:, 2::3].flatten(0, 1).repeat(4, 1),
            -torch.inf,
        )
        yield q, rem, v


def high_mask(packet):
    packed = packet[0][3]
    bits = np.frombuffer(zlib.decompress(packed.cpu().numpy()), dtype=np.uint8)
    return torch.from_numpy(np.unpackbits(bits).reshape(36, 8, -1)).cuda().bool()


def fit(obj, kv, info, approx, packet, damp, bias):
    mask = high_mask(packet)
    n = mask.size(-1)

    def output(q, k, v, extra, extra_v):
        t = (q @ k.transpose(1, 2)).float() / 128**0.5
        a = torch.cat((t, extra), -1).softmax(-1)
        y = a.bfloat16() @ torch.cat((v, extra_v), 1)
        return y.float(), t, a[:, :, :n]

    scalars = []
    shifts = []
    for i, (q, extra, extra_v) in enumerate(measured(obj, kv, info)):
        target = output(q, kv[i][0][0], kv[i][1][0], extra, extra_v)[0]
        k, v, _ = approx[i]
        mean, logits, prob = output(q, k[0], v[0], extra, extra_v)
        diff = target - mean
        vecs = []
        for high in (False, True):
            g = mask[i] == high
            g[:, :4] = g[:, -4:] = False
            p = prob * g[:, None]
            derivative = p * logits
            vecs.append(
                (derivative.bfloat16() @ v[0]).float()
                - derivative.sum(-1, keepdim=True) * mean
            )
            vecs.append((p.bfloat16() @ v[0]).float())
        design = torch.stack(vecs, 1).flatten(2)
        h = design @ design.transpose(1, 2)
        diag = h.diagonal(dim1=1, dim2=2)
        ridge = diag * 0.45 + diag.mean(-1, True) * 0.008 + 1e-7
        b = design @ diff.flatten(1)[:, :, None]
        x = (
            torch.linalg.solve_ex(h + torch.diag_embed(ridge), b)[0]
            .nan_to_num()
            .clamp(-0.12, 0.12)
            * damp
        )
        scalars.append(x.reshape(8, 2, 2))
        if bias:
            rest = diff - (x.transpose(1, 2) @ design).reshape_as(diff)
            mass = prob[:, :, :4].sum(-1, True)
            offset = (rest * mass).mean(1) / (mass.square().mean(1) + 0.025)
            shifts.append(bias * offset)
    if shifts:
        shift = torch.stack(shifts)
        step = (shift.abs().amax(-1, True).clamp_min(1e-5) / 127).half()
        correction = (
            (shift / step).round().clamp(-127, 127).to(torch.int8).cpu(),
            step.cpu(),
        )
    else:
        correction = None
    return torch.stack(scalars).half().cpu(), correction


def change(layers, packet, delta):
    gain, bias = delta
    mask = high_mask(packet)
    gain = gain.cuda().float()
    if bias:
        shift = bias[0].cuda().float() * bias[1].cuda()
    for i, (k, v, _) in enumerate(layers):
        for j, t in enumerate((k, v)):
            factor = 1 + torch.where(
                mask[i, :, 4:-4], gain[i, :, 1, j, None], gain[i, :, 0, j, None]
            )
            t[0, :, 4:-4].mul_(factor[:, :, None])
        if bias:
            v[0, :, :4].add_(shift[i, :, None])
    return layers


def attach(obj, damp, bias):
    enc, dec = obj.compress, obj.decompress

    @torch.inference_mode()
    def encode(self, kv, queries, info):
        packet = enc(kv, queries, info)
        layers = dec(packet)
        return packet, fit(self, kv, info, layers, packet, damp, bias)

    @torch.inference_mode()
    def decode(self, blob):
        packet, delta = blob
        return change(dec(packet), packet, delta)

    obj.compress = MethodType(encode, obj)
    obj.decompress = MethodType(decode, obj)
