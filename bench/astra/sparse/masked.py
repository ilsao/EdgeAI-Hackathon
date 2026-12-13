"""Teacher-forced KL support for partly evicted head-wise prefix caches."""
from contextlib import ExitStack

import torch
from transformers import DynamicCache


@torch.inference_mode()
def forced(model, layers, suffix, targets, n):
    """Match teacher.forced() offsets and token targets with per-layer masks."""
    x = torch.cat([suffix, targets[:-1]])[None]
    width = x.shape[1]
    pos = torch.arange(n, n + width, device=x.device)
    causal = torch.ones(width, width, device=x.device, dtype=torch.bool).tril_()
    cache = DynamicCache.from_legacy_cache([pair[:2] for pair in layers])

    with ExitStack() as stack:
        for block, layer in zip(model.model.layers, layers, strict=True):
            prefix = layer[2] if len(layer) == 3 else torch.ones(
                layer[0].shape[:-1], dtype=torch.bool, device=x.device
            )

            def mask(_module, args, kwargs, *, prefix=prefix):
                # Materialize only one layer's [1,32,width,n+width] mask.
                visible = prefix[:, :, None].expand(-1, -1, width, -1)
                full = torch.cat([visible, causal.expand(1, prefix.size(1), -1, -1)], -1)
                kwargs["attention_mask"] = full.repeat_interleave(4, dim=1)
                return args, kwargs

            h = block.self_attn.register_forward_pre_hook(mask, with_kwargs=True)
            stack.callback(h.remove)
        out = model(
            input_ids=x,
            position_ids=pos[None],
            cache_position=pos,
            past_key_values=cache,
            use_cache=True,
            attention_mask={"full_attention": None},
            logits_to_keep=len(targets),
        )
    return out.logits[0].float().log_softmax(-1)

