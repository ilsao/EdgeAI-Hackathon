"""Question-independent Qwen3-8B codec.

The encoder uses output-weighted self-reconstruction to rank KV rows.
The wire format is a packed position bitmap, separately scaled INT8
boundaries, product codes and two one-byte length corrections per row.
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
    digits = 2.5
    priority = 0.6
    ratio = 175.5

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

    def select(self, scores, ids):
        scores = scores.clone()
        n = scores.size(-1)
        # Interpolate raw replay peaks and sensitivity-weighted relative peaks.
        mean = scores[:, :, 4:-4].mean(-1, keepdim=True).clamp_min(1e-8)
        scores *= self.params["sensitivity"][:, :, None].pow(self.priority) / mean.pow(
            self.priority
        )
        # Protect multi-token numbers and their immediate boundaries.
        if self.digits != 1:
            tokens = [
                self.tok.encode(str(i), add_special_tokens=False)[0] for i in range(10)
            ]
            number = torch.isin(ids, ids.new_tensor(tokens)).float()
            neighborhood = torch.nn.functional.max_pool1d(
                number.reshape(1, 1, n), 5, 1, 2
            )
            scores *= 1 + (self.digits - 1) * (0.6 * number + 0.4 * neighborhood)
        scores[:, :, :4] = -1
        scores[:, :, -4:] = -1
        # The byte budget is global across all 36 layers and 8 KV heads.
        # Each head gets 8 boundary rows of 2 * (128 INT8 + FP16 step)
        # and one bitmap bit per input position, before lossless compression.
        # Two more bytes per retained row encode norm corrections.
        cost = 2 + sum(128 // group for group in self.groups)
        budget = max(1, int((n * 512 / self.ratio - 2080 - n / 8) * 288 / cost))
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
        scores = self.importance(kv, queries, info)
        return self.pack(kv, scores, info)

    def pack(self, kv, scores, info):
        ids = torch.as_tensor(info["input_ids"], device=scores.device).reshape(-1)
        mask = self.select(scores, ids)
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
