"""Apply contest-style optional per-KV-head visibility during single-token decode."""
from contextlib import ExitStack

import torch

from prompt_audit import complete


def complete_masked(model, tok, layers, ids, cut, limit):
    pairs = [layer[:2] for layer in layers]
    with ExitStack() as hooks:
        for i, layer in enumerate(layers):
            if len(layer) == 2:
                continue
            k, _, visible = layer
            assert visible.dtype == torch.bool and visible.shape == k.shape[:3]
            attention = model.model.layers[i].self_attn
            # SDPA uses query-head masks. All subsequent real tokens remain visible.
            mask = torch.nn.functional.pad(visible, (0, ids.size(1)-cut+limit), value=True)
            mask = mask.repeat_interleave(attention.num_key_value_groups, dim=1).unsqueeze(2)

            def inject(module, args, kwargs, *, mask=mask, layer_index=i):
                cache = kwargs["past_key_values"]
                width = cache.get_seq_length(layer_index) + kwargs["hidden_states"].shape[1]
                kwargs["attention_mask"] = mask[..., :width]
                return args, kwargs

            handle = attention.register_forward_pre_hook(inject, with_kwargs=True)
            hooks.callback(handle.remove)
        return complete(model, tok, pairs, ids, cut, limit)
