"""Query-agnostic Qwen3-8B KV compression with output-weighted replay and scaled PQ.

Only the encoder uses the language model. Each retained middle row stores a
16-bit position, two 16-byte product codes, and two one-byte gains. The
first and last four positions retain their original BF16 keys and values.
"""

import itertools
import re
from contextlib import ExitStack
from pathlib import Path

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
    groups = (8, 8)
    gain = (1.0, 0.75)
    digits = 2.5
    ratio = 101.5

    def __init__(self, model, tokenizer):
        self.model, self.tok = model, tokenizer
        asset = torch.load(
            Path(__file__).with_name("assets.pt"), map_location="cpu", weights_only=True
        )
        self.params = {k: asset[k].cuda() for k in ("basis", "mean", "scale")}
        self.params["pq8"] = asset["book"].cuda()

    @torch.inference_mode()
    def importance(self, kv, queries, info, offset):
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
                    input_ids=replay,
                    past_key_values=cache,
                    use_cache=True,
                    position_ids=torch.arange(
                        n + offset, n + offset + replay.size(1), device=ids.device
                    )[None]
                    if offset
                    else None,
                )
            del score_hook, cache
        return scores

    def select(self, scores, ids, offset):
        # Multi-token numbers benefit from preserving surrounding keys.
        scores = scores.clone()
        n = scores.size(-1)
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
        # The ratio includes margin for counts and torch.save framing.
        cost = 4 + sum(128 // group for group in self.groups)
        budget = max(
            1,
            min(
                (n - 8) * 288,
                int(((n + offset) * 512 / self.ratio - 4096) * 288 / cost),
            ),
        )
        mask = torch.zeros_like(scores.flatten(), dtype=torch.bool)
        mask[scores.flatten().topk(budget, sorted=False).indices] = True
        return mask.view_as(scores)

    def coordinates(self, layer, head, group, code):
        # The calibration books interleave components in PCA variance order.
        book = self.params["pq" + str(group)][layer, head]
        index = torch.arange(128 // group, device=book.device)
        z = book[index[None], code.long()].transpose(1, 2).reshape(-1, 128)
        return z.float() * self.params["scale"][layer, head]

    def quantize(self, x, layer, head, group, power):
        x = x.float() - self.params["mean"][layer, head]
        z = (x @ self.params["basis"][layer, head].float()) / self.params["scale"][
            layer, head
        ]
        book = self.params["pq" + str(group)][layer, head].float()
        bias = book.square().sum(-1)[:, None]
        parts = []
        for block in z.split(1024):
            q = block.reshape(-1, group, 128 // group).permute(2, 0, 1)
            parts.append((2 * (q @ book.transpose(1, 2)) - bias).argmax(-1).T.byte())
        code = torch.cat(parts)
        approx = self.coordinates(layer, head, group, code)
        # Restore the centered vector length lost to centroid shrinkage.
        gain = (x.norm(dim=1) / approx.norm(dim=1).clamp_min(1e-6)).pow(power)
        return code, (gain * 96).round().clamp(1, 255).byte()

    @staticmethod
    def compact(text):
        """Create an internal dictionary only for highly redundant records.

        In a consecutively labelled list, reuse the original slot labels in
        order and store each distinct full body once. For repeated forms with
        a short final field, retain the leading fields and that final field.
        This pass sees only the prefix, with no downstream request.
        """
        blocks = text.split("\n\n")
        if len(blocks) < 7:
            return None
        items = blocks[1:]
        numbered = [
            re.fullmatch(r"(([^\d\n]{0,24})(\d{1,5})[.:、：)] *)((?s:.{100,}))", x)
            for x in items
        ]
        if all(numbered) and len({m[2] for m in numbered}) == 1:
            numbers = [int(m[3]) for m in numbered]
            if all(b == a + 1 for a, b in itertools.pairwise(numbers)):
                unique = list(dict.fromkeys(m[4] for m in numbered))
                if len(unique) <= 0.85 * len(items):
                    # Dictionary entries carry their entire original body.
                    return "\n\n".join(
                        [blocks[0]]
                        + [numbered[i][1] + body for i, body in enumerate(unique)]
                    )
        records = [x.splitlines() for x in items]
        if not all(len(lines) >= 3 for lines in records):
            return None
        titles = {lines[0] for lines in records}
        if len(titles) != 1 or not re.fullmatch(r"[^:：]{1,18}[:：]", records[0][0]):
            return None
        tags = [
            re.fullmatch(r"([^:：]{1,12})[:：].{1,24}", lines[-1]) for lines in records
        ]
        if all(tags) and len({tag[1] for tag in tags}) == 1:
            return "\n\n".join(
                [blocks[0]]
                + ["\n".join((lines[0], lines[1], lines[-1])) for lines in records]
            )
        return None

    @torch.inference_mode()
    def compress(self, kv, queries, info):
        n = kv[0][0].size(2)
        ids = torch.as_tensor(info["input_ids"], device="cuda").reshape(1, -1)
        document = self.tok.decode(ids[0].tolist(), clean_up_tokenization_spaces=False)
        shorter = self.compact(document)
        offset = 0
        if shorter is not None:
            tokens = self.tok.encode(shorter, add_special_tokens=False)
            if 32 <= len(tokens) < n:
                ids = ids.new_tensor([tokens])
                offset = n - len(tokens)
                # Replay a shortened article inside the encoder. The last
                # key retains the absolute RoPE position of the original tail.
                pos = torch.arange(offset, n, device=ids.device)[None]
                output = self.model.model(
                    input_ids=ids, position_ids=pos, use_cache=True
                )
                kv = list(output.past_key_values.to_legacy_cache())
                del output
                info = {"input_ids": ids}
        scores = self.importance(kv, queries, info, offset)
        return self.pack(kv, scores, info, offset)

    def pack(self, kv, scores, info, offset):
        ids = torch.as_tensor(info["input_ids"], device=scores.device).reshape(-1)
        mask = self.select(scores, ids, offset)
        counts = mask.sum(-1).tolist()
        positions, edges = [], []
        fields = [[], [], [], []]
        for layer, pair in enumerate(kv):
            edges.append(
                torch.stack([torch.cat((x[0, :, :4], x[0, :, -4:]), 1) for x in pair])
            )
            for h, count in enumerate(counts[layer]):
                if not count:
                    continue
                pos = mask[layer, h].nonzero().flatten()
                positions.append((pos + offset).short())
                for j, stream in enumerate(pair):
                    x = stream[0, h, pos]
                    if j == 0:
                        x = rotary(x, pos + offset, True)
                    code, gain = self.quantize(
                        x, layer, h + 8 * j, self.groups[j], self.gain[j]
                    )
                    fields[j].append(code)
                    fields[j + 2].append(gain)
        return (
            counts,
            torch.stack(edges).cpu(),
            torch.cat(positions).cpu(),
            *(torch.cat(xs).cpu() for xs in fields),
        )

    @torch.inference_mode()
    def decompress(self, compressed):
        counts = compressed[0]
        edges, positions, kc, vc, kg, vg = [t.cuda() for t in compressed[1:]]
        positions = positions.long()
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
                    x = (z @ self.params["basis"][layer, idx].float().T) * (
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
