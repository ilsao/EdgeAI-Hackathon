"""Public prefill from bench/v13/lb_run.py for matching the baseline protocol."""
from reference import rotate_half
# From https://github.com/ilsao/EdgeAI-Hackathon/blob/11033b57f74cf15ef73c2ad68400e3e7c40db18f/harness/lib.py
def prefill(model, input_ids, compressor, query_window):
    """Run prefill, call compressor.observe_prefill per layer, return
    (kv list, queries list (last W), first_token_logits)."""
    layers = model.model.layers
    S = input_ids.shape[1]
    W = S if query_window is None or query_window <= 0 else min(query_window, S)
    q_tail = [None] * len(layers)
    handles = []

    def make_hook(li):
        # official: observe_prefill is called after each layer's attention
        def hook(mod, args, kwargs, output):
            hs = kwargs.get("hidden_states", args[0] if args else None)
            cos, sin = kwargs["position_embeddings"]
            B, T, _ = hs.shape
            hd = mod.head_dim
            q = mod.q_norm(mod.q_proj(hs).view(B, T, -1, hd)).transpose(1, 2)
            k = mod.k_norm(mod.k_proj(hs).view(B, T, -1, hd)).transpose(1, 2)
            v = mod.v_proj(hs).view(B, T, -1, hd).transpose(1, 2)
            c, s = cos.unsqueeze(1), sin.unsqueeze(1)
            q = q * c + rotate_half(q) * s
            k = k * c + rotate_half(k) * s
            q_tail[li] = q[:, :, -W:].contiguous().clone()
            if hasattr(compressor, "observe_prefill"):
                compressor.observe_prefill(
                    li, hs.clone(), q.contiguous(), k.contiguous(), v.contiguous()
                )

        return hook

    try:
        for i, layer in enumerate(layers):
            handles.append(
                layer.self_attn.register_forward_hook(make_hook(i), with_kwargs=True)
            )
        out = model(input_ids=input_ids, use_cache=True, logits_to_keep=1)
    finally:
        for h in handles:
            h.remove()
    cache = out.past_key_values
    kv = []
    for i in range(len(layers)):
        if hasattr(cache, "layers"):
            k, v = cache.layers[i].keys, cache.layers[i].values
        else:
            k, v = cache.key_cache[i], cache.value_cache[i]
        kv.append((k, v))
    logits = out.logits[0, -1].float()
    del out
    return kv, q_tail, logits


