"""Offline ablation of omitted cross-chunk competition during replay."""

from contextlib import ExitStack

import torch
from transformers import DynamicCache


@torch.inference_mode()
def importance(self, kv, queries, info):
    """Score each head-position by its peak contribution during reconstruction.

    The model sees the original full cache plus a teacher-forced chunk.
    Use a full document softmax denominator and the causal replay prefix.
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
        w = layer.self_attn.o_proj.weight.reshape(-1, 32, 128).transpose(0, 1).float()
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
            # All original keys precede the replay, so no causal mask is
            # needed for the flash-attention log partition of the prefix.
            prefix = keys[:, :n].repeat_interleave(4, dim=0)[None]
            _, lse, *_ = torch.ops.aten._scaled_dot_product_flash_attention(
                q.reshape(1, 32, -1, 128), prefix, prefix, 0.0, False, False
            )
            lse = lse.reshape(8, 4, -1, 1)
            for i in range(0, replay.size(1), 128):
                qq = q[:, :, i : i + 128]
                logits = (qq.flatten(1, 2) @ local.transpose(1, 2)).reshape(
                    8, 4, qq.size(2), -1
                ).float() / 128**0.5
                logits[..., end:].masked_fill_(
                    positions[None, :] > positions[i : i + 128, None], -torch.inf
                )
                causal = logits[..., end:].logsumexp(-1, keepdim=True)
                denom = torch.logaddexp(causal, lse[:, :, i : i + 128])
                prob = (logits[..., skip:end] - denom).exp()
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
            self.model.model(input_ids=replay, past_key_values=cache, use_cache=True)
        del score_hook, cache
    return scores
