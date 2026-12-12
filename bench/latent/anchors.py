"""Measure cross-document attention using short independent context continuations."""

from contextlib import ExitStack
from types import MethodType

import torch
from transformers import DynamicCache


def anchors(obj, kv, info):
    ids = torch.as_tensor(info["input_ids"], device="cuda").reshape(-1)
    n = len(ids)
    count = max(40, n // 96)
    starts = torch.linspace(12, n - 32, count, device=ids.device).long()
    excerpt = ids[starts[:, None] + torch.arange(22, device=ids.device)]

    def tokens(text):
        return ids.new_tensor(obj.tok.encode(text, add_special_tokens=False))[
            None
        ].expand(count, -1)

    mid = tokens("<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n")
    query = torch.cat(
        (
            tokens("\n\nContinue this excerpt verbatim:\n"),
            excerpt[:, :12],
            mid,
            excerpt[:, 12:],
        ),
        1,
    )
    width = query.size(1)
    skip = width - 10
    peaks = torch.zeros((36, 8, n), device="cuda")
    for block in query.split(20):
        rows = len(block)
        length = rows * width
        cache = DynamicCache.from_legacy_cache(kv)
        positions = torch.arange(length, device="cuda")
        causal = (positions[:, None] >= positions[None]) & (
            (positions[:, None] // width) == (positions[None] // width)
        )
        mask = torch.nn.functional.pad(causal, (n, 0), value=True)[None, None]

        def observe(module, args, kw, *, rows=rows):
            i = module.layer_idx
            h = kw["hidden_states"]
            q = module.q_norm(module.q_proj(h).view(1, -1, 32, 128)).transpose(1, 2)
            co, si = kw["position_embeddings"]
            a, b = q.chunk(2, -1)
            q = q * co[:, None] + torch.cat((-b, a), -1) * si[:, None]
            q = q.reshape(8, 4, rows, width, 128)[:, :, :, skip - 1 : -1].flatten(1, 3)
            k = kv[i][0][0]
            # Start-of-document sinks compete with all article rows.
            for part in q.split(384, dim=1):
                z = (part @ k.transpose(1, 2)).float() / 128**0.5
                att = z.softmax(-1)
                peaks[i] = torch.maximum(peaks[i], att.amax(1))

        with ExitStack() as stack:
            for layer in obj.model.model.layers:
                handle = layer.self_attn.register_forward_pre_hook(
                    observe, with_kwargs=True
                )
                stack.callback(handle.remove)
            obj.model.model(
                input_ids=block.reshape(1, -1),
                past_key_values=cache,
                use_cache=True,
                position_ids=(n + positions % width)[None],
                attention_mask={"full_attention": mask},
            )
        del cache
    for i, (_, v) in enumerate(kv):
        peaks[i] *= v[0].float().norm(dim=-1)
    return peaks


def combine(scores, cross, alpha):
    def center(x):
        return x[:, :, 4:-4].mean(-1, True).clamp_min(1e-9)

    m = center(scores)
    other = m * cross / center(cross)
    # Clip the extreme values from exactly matched local excerpts.
    other = torch.minimum(other, 30 * m)
    result = scores + alpha * other
    return result * m / center(result)


def attach(obj, alpha):
    orig = obj.importance

    def importance(self, kv, qs, info):
        scores = orig(kv, qs, info)
        extra = anchors(self, kv, info)
        return combine(scores, extra, float(alpha))

    obj.importance = MethodType(importance, obj)
