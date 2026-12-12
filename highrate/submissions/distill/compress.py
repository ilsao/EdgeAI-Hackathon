"""Question-independent Qwen3-8B codec.

The encoder ranks head-position pairs by self-reconstruction and a learned
head bias, then adjusts the retained vectors using sampled replay queries.
The wire format is a packed position bitmap, separately scaled INT8
boundaries, product codes and two four-bit gains per row.
Only fixed activation statistics and the packet are needed at restoration.
"""

import zlib
from contextlib import ExitStack
from pathlib import Path

import numpy as np
import torch
from transformers import DynamicCache


def rotary(x, positions, inverse=False):
    freq = positions.float()[:, None] * 1000000 ** (
        -torch.arange(0, 128, 2, device=x.device) / 128
    )
    co, si = freq.cos(), freq.sin()
    if inverse:
        si = -si
    a, b = x.float().chunk(2, -1)
    return torch.cat((a * co - b * si, b * co + a * si), -1)


class KVCompressor:
    query_window = 32
    groups = (8, 16)
    gain = (1.0, 1.0)
    priority = 0.6
    ratio = 171.0

    def __init__(self, model, tokenizer):
        self.model, self.tok = model, tokenizer
        asset = torch.load(
            Path(__file__).with_name("assets.pt"), map_location="cpu", weights_only=True
        )
        self.params = {k: tensor.cuda() for k, tensor in asset.items()}

    @torch.inference_mode()
    def importance(self, kv, queries, info):
        """Score each head-position by its peak contribution during reconstruction.

        The model sees the original full cache plus a teacher-forced chunk.
        Score only that chunk against sinks and the causal replay prefix.
        """
        n = kv[0][0].size(2)
        scores = torch.empty(len(kv), 8, n, device="cuda")
        ids = torch.as_tensor(info["input_ids"], device="cuda").reshape(1, -1)
        assert ids.size(1) == n
        inst = self.tok.encode(
            "\n\nRepeat the preceding passage exactly, starting here:\n",
            add_special_tokens=False,
        )
        suffix = self.tok.encode(
            "<|im_end|>\n<|im_start|>assistant\n", add_special_tokens=False
        )
        grams = []
        for layer in self.model.model.layers:
            # Local compression-only temporaries. Output weights never enter assets or decompression.
            w = (
                layer.self_attn.o_proj.weight.reshape(-1, 32, 128)
                .transpose(0, 1)
                .float()
            )
            grams.append(w.transpose(1, 2) @ w)
        for start in range(0, n, 1024):
            stop = min(n, start + 1024)
            replay = torch.cat(
                (
                    ids.new_tensor([inst]),
                    ids[:, max(0, start - 8) : start],
                    ids.new_tensor([suffix]),
                    ids[:, start:stop],
                ),
                1,
            )
            cache = DynamicCache.from_legacy_cache(kv)

            def score_hook(
                module,
                args,
                kw,
                output,
                *,
                cache=cache,
                start=start,
                stop=stop,
                replay=replay,
            ):
                index = module.layer_idx
                h = kw["hidden_states"]
                q = module.q_norm(module.q_proj(h).view(1, -1, 32, 128)).transpose(1, 2)
                co, si = kw["position_embeddings"]
                a, b = q.chunk(2, -1)
                q = q * co[:, None] + torch.cat((-b, a), -1) * si[:, None]
                q = q[0].reshape(8, 4, -1, 128)
                keys = cache.layers[index].keys[0]
                local = torch.cat(
                    (keys[:, : min(4, start)], keys[:, start:stop], keys[:, n:]), 1
                )
                skip = min(4, start)
                end = skip + stop - start
                value = kv[index][1][0, :, start:stop].float()[:, None]
                gram = grams[index].reshape(8, 4, 128, 128)
                influence = ((value @ gram) * value).sum(-1).clamp_min(0).sqrt()
                residual_norm = h[0].float().norm(dim=-1).clamp_min(1e-6)
                peak = scores.new_zeros(8, stop - start)
                positions = torch.arange(replay.size(1), device="cuda")
                for i in range(0, replay.size(1), 128):
                    qq = q[:, :, i : i + 128]
                    logits = (qq.flatten(1, 2) @ local.transpose(1, 2)).reshape(
                        8, 4, qq.size(2), -1
                    ).float() / 128**0.5
                    logits[..., end:].masked_fill_(
                        positions[None, :] > positions[i : i + 128, None], -torch.inf
                    )
                    prob = logits.softmax(-1)[..., skip:end]
                    weighted = (
                        prob
                        * influence[:, :, None]
                        / residual_norm[i : i + qq.size(2)][None, None, :, None]
                    )
                    peak = torch.maximum(peak, weighted.amax((1, 2)))
                scores[index, :, start:stop] = peak

            with ExitStack() as stack:
                for layer in self.model.model.layers:
                    handle = layer.self_attn.register_forward_hook(
                        score_hook, with_kwargs=True
                    )
                    stack.callback(handle.remove)
                self.model.model(
                    input_ids=replay, past_key_values=cache, use_cache=True
                )
            del score_hook, cache
        return scores

    def select(self, scores, ratio):
        scores = scores.clone()
        n = scores.size(-1)
        # Interpolate raw replay peaks and sensitivity-weighted relative peaks.
        mean = scores[:, :, 4:-4].mean(-1, keepdim=True).clamp_min(1e-8)
        scores *= self.params["sensitivity"][:, :, None].pow(self.priority) / mean.pow(
            self.priority
        )
        scores *= self.params["delta"][:, :, None].exp()
        scores[:, :, :4] = -1
        scores[:, :, -4:] = -1
        # The byte budget is global across all 36 layers and 8 KV heads.
        # Each head gets 8 boundary rows of 2 * (128 INT8 + FP16 step)
        # and one bitmap bit per input position, before lossless compression.
        # Each retained row uses one more byte for the two norm corrections.
        cost = 1 + sum(128 // group for group in self.groups)
        budget = max(1, int((n * 512 / ratio - 2080 - n / 8) * 288 / cost))
        mask = torch.zeros_like(scores.flatten(), dtype=torch.bool)
        mask[scores.flatten().topk(budget, sorted=False).indices] = True
        return mask.view_as(scores)

    def coordinates(self, layer, head, group, code):
        # The calibration books interleave components in PCA variance order.
        book = self.params["keys" if head < 8 else "values"][layer, head % 8]
        index = torch.arange(128 // group, device=book.device)
        z = book[index[None], code.long()].transpose(1, 2).reshape(-1, 128)
        return z.float() * self.params["scale"][layer, head]

    def quantize(self, x, layer, head, group, power):
        x = x.float() - self.params["mean"][layer, head]
        z = (x @ self.params["basis"][layer, head].float()) / self.params["scale"][
            layer, head
        ]
        book = self.params["keys" if head < 8 else "values"][layer, head % 8].float()
        bias = book.square().sum(-1)[:, None]
        parts = []
        for block in z.split(1024):
            q = block.reshape(-1, group, 128 // group).permute(2, 0, 1)
            parts.append((2 * (q @ book.transpose(1, 2)) - bias).argmax(-1).T.byte())
        code = torch.cat(parts)
        approx = self.coordinates(layer, head, group, code)
        # Restore length in the metric used to fit each product codebook.
        gain = (
            (z * self.params["scale"][layer, head]).norm(dim=1)
            / approx.norm(dim=1).clamp_min(1e-6)
        ).pow(power)
        return code, (gain * 96).round().clamp(1, 255).byte()

    @torch.inference_mode()
    def compress(self, kv, queries, info):
        scores, probe = observe(self, kv, queries, info)
        packet = self.pack(kv, scores, self.ratio)
        # Reserve space for torch.save framing and counts, and recover if the
        # bitmap compresses unusually poorly. No cross-document size estimates.
        n = scores.size(-1)
        predicted = sum(t.nbytes for t in packet[1:-1]) + 16384
        if predicted > n * 147456 / 173.7:
            packet = self.pack(kv, scores, 176.0)
        counts, edge, step, mask, kc, vc, kg, vg = refine(self, kv, packet, probe)

        def nibble(g):
            return (10 * (g.float() / 88).log2()).round().clamp(0, 15).byte()

        return counts, edge, step, mask, kc, vc, 16 * nibble(kg) + nibble(vg)

    def pack(self, kv, scores, ratio):
        mask = self.select(scores, ratio)
        counts = mask.sum(-1).tolist()
        edges = []
        fields = [[], [], [], []]
        for layer, pair in enumerate(kv):
            edges.append(
                torch.stack([torch.cat((x[0, :, :4], x[0, :, -4:]), 1) for x in pair])
            )
            for h, count in enumerate(counts[layer]):
                if not count:
                    continue
                pos = mask[layer, h].nonzero().flatten()
                for j, stream in enumerate(pair):
                    x = stream[0, h, pos]
                    if j == 0:
                        x = rotary(x, pos, True)
                    code, gain = self.quantize(
                        x, layer, h + 8 * j, self.groups[j], self.gain[j]
                    )
                    fields[j].append(code)
                    fields[j + 2].append(gain)
        edges = torch.stack(edges).float()
        step = (edges.abs().amax(-1, keepdim=True).clamp_min(1e-5) / 127).half()
        codes = (edges / step).round().clamp(-127, 127).to(torch.int8)
        bits = np.packbits(mask.cpu().numpy())
        packed = torch.frombuffer(bytearray(zlib.compress(bits, 1)), dtype=torch.uint8)
        return (
            counts,
            codes.cpu(),
            step.cpu(),
            packed,
            *(torch.cat(xs).cpu() for xs in fields),
        )

    @torch.inference_mode()
    def decompress(self, compressed):
        *fields, gains = compressed

        def expand(g):
            return (88 * torch.exp2(g.float() * 0.1)).round().byte()

        layers = self.restore((*fields, expand(gains // 16), expand(gains % 16)))
        # Fixed, head-specific calibration for the quantized middle rows.
        for l, layer in enumerate(layers):
            count = layer[2][0].sum(-1)
            pos = torch.arange(layer[0].size(2), device="cuda")
            inside = (pos[None] >= 4) & (pos[None] < count[:, None] - 4)
            for stream, x in enumerate(layer[:2]):
                x[0].mul_(
                    torch.where(inside, self.params["factor"][stream, l, :, None], 1.0)[
                        :, :, None
                    ]
                )
        return layers

    def restore(self, compressed):
        counts, codes, step, packed, *streams = compressed
        edges = (codes.cuda().float() * step.cuda()).bfloat16()
        bits = np.frombuffer(zlib.decompress(packed.cpu().numpy()), dtype=np.uint8)
        mask = torch.from_numpy(np.unpackbits(bits).reshape(288, -1)).cuda()
        positions = mask.nonzero()[:, 1]
        kc, vc, kg, vg = [t.cuda() for t in streams]
        offset = 0
        result = []
        for layer, sizes in enumerate(counts):
            width = max(sizes) + 8
            out = edges.new_zeros((2, 1, 8, width, 128))
            out[:, 0, :, :4] = edges[layer, :, :, :4]
            for h, n in enumerate(sizes):
                out[:, 0, h, n + 4 : n + 8] = edges[layer, :, h, 4:]
                if n == 0:
                    continue
                sl = slice(offset, offset + n)
                for j, (codes, gains) in enumerate(((kc, kg), (vc, vg))):
                    idx = h + 8 * j
                    z = self.coordinates(layer, idx, self.groups[j], codes[sl])
                    x = (z @ self.params["inverse"][layer, idx].float()) * (
                        gains[sl, None].float() / 96
                    )
                    x += self.params["mean"][layer, idx]
                    if j == 0:
                        x = rotary(x, positions[sl])
                    out[j, 0, h, 4 : 4 + n] = x.bfloat16()
                offset += n
            valid = (
                torch.arange(width, device=out.device)[None]
                < torch.tensor(sizes, device=out.device)[:, None] + 8
            )
            result.append((out[0], out[1], valid[None]))
        assert offset == positions.numel()
        return result


def observe(obj, kv, qs, info):
    """Sample queries from the same teacher-forced pass used to select rows."""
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


def refine(obj, kv, packet, probe):
    """Refit row gains and boundary values while the original KV is available."""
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
    restored = obj.restore(packet)
    edge = edge.cuda().float() * step.cuda()
    kg = kg.cuda()
    vg = vg.cuda()
    offset = 0
    ka, va, ba = 1.0, 0.5, 0.3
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
        # Fit per-row gains to high-attention directions, regularizing toward the norm correction.
        pos = mask[i].nonzero()[:, 1]
        mean = obj.params["mean"][i, :8, None].expand(-1, width, -1)[middle].float()
        center = torch.zeros_like(kh[0])
        center[middle] = rotary(mean, pos).to(kh.dtype)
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
        # Approximate a regularized diagonal update for the value gains.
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
        # Fit the residual on four frequently attended boundary values.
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
