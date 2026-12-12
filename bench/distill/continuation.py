"""Prefill the delayed question in causal blocks, keeping original RoPE offsets."""

from contextlib import ExitStack

import torch
import torch.nn.functional as F
from common import generate
from transformers import DynamicCache


def complete_batched(model, tok, layers, ids, cut, limit):
    cache = DynamicCache.from_legacy_cache([part[:2] for part in layers])
    with ExitStack() as stack:
        for layer, part in zip(model.model.layers, layers, strict=True):
            if len(part) == 3:
                prefix = part[2]
            else:
                prefix = torch.ones(
                    part[0].shape[:-1], dtype=torch.bool, device=ids.device
                )
            extra = ids.size(1) - cut + limit
            visible = (
                F.pad(prefix, (0, extra), value=True)
                .repeat_interleave(4, dim=1)
                .unsqueeze(2)
            )

            def mask(module, args, kw, *, visible=visible):
                past = kw["past_key_values"].get_seq_length(module.layer_idx)
                width = kw["hidden_states"].size(1)
                allowed = visible[..., : past + width]
                if width > 1:
                    allowed = allowed.expand(-1, -1, width, -1).clone()
                    allowed[..., past:] = torch.ones(
                        width, width, device=allowed.device, dtype=torch.bool
                    ).tril()
                kw["attention_mask"] = allowed
                return args, kw

            handle = layer.self_attn.register_forward_pre_hook(mask, with_kwargs=True)
            stack.callback(handle.remove)
        for start in range(cut, ids.size(1), 128):
            end = min(ids.size(1), start + 128)
            pos = torch.arange(start, end, device=ids.device)
            output = model(
                input_ids=ids[:, start:end],
                past_key_values=cache,
                use_cache=True,
                cache_position=pos,
                position_ids=pos[None],
                attention_mask={"full_attention": None},
                logits_to_keep=1,
            )
            cache = output.past_key_values
        first = output.logits[0, -1].argmax().item()
        eos = model.generation_config.eos_token_id
        stop = set(eos if isinstance(eos, list) else [eos])
        tokens = generate(
            model, list(cache.to_legacy_cache()), first, ids.size(1), limit, stop
        )
    return tok.decode(tokens, skip_special_tokens=True)
