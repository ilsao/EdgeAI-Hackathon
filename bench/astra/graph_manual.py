"""Local-only acceleration for bench/v13/reference.py's manual Qwen3 GQA.

The reference implementation is adapted from the exp/dxnn1u harness at
https://github.com/ilsao/EdgeAI-Hackathon/tree/11033b57f74cf15ef73c2ad68400e3e7c40db18f/harness

Import greedy_decode in place of reference.greedy_decode. Optional prepare(model)
captures once before timing. check(model, tok, cache, context_length, **kwargs)
compares every forced and generated step with the reference before deployment.

This helper assumes a single stream, a frozen eval model and no module hooks
except on lm_head. It never captures a question, a cache or an attention mask.
Timing here is for local validation throughput only.
"""

from weakref import WeakKeyDictionary

import torch
from reference import greedy_decode as _reference, rotate_half


_plans = WeakKeyDictionary()


class _Plan:
    def __init__(self, model):
        cfg, m = model.config, model.model
        heads, kv, dim = cfg.num_attention_heads, cfg.num_key_value_heads, cfg.head_dim
        dev = next(model.parameters()).device
        if dev.type != "cuda" or dev.index != torch.cuda.current_device() or model.training:
            raise ValueError("Expected a frozen eval model on the current CUDA device")
        self.stream = torch.cuda.current_stream()
        self.token = torch.zeros((1, 1), device=dev, dtype=torch.long)
        self.cos = torch.ones(dim, device=dev, dtype=torch.bfloat16)
        self.sin = torch.zeros_like(self.cos)
        self.o = torch.zeros((kv, heads // kv, dim), device=dev, dtype=torch.bfloat16)
        self.inv_freq = 1.0 / (
            cfg.rope_theta ** (torch.arange(0, dim, 2, dtype=torch.float32, device=dev) / dim)
        )

        def stage(i, h):
            # Join the preceding layer's attention output to this layer's QKV.
            if i == 0:
                h = m.embed_tokens(self.token)
            else:
                prev = m.layers[i - 1]
                h = h + prev.self_attn.o_proj(self.o.reshape(1, 1, -1))
                h = h + prev.mlp(prev.post_attention_layernorm(h))
            if i == len(m.layers):
                return m.norm(h), None
            layer = m.layers[i]
            a = layer.self_attn
            x = layer.input_layernorm(h)
            q = a.q_norm(a.q_proj(x).view(1, 1, heads, dim)).transpose(1, 2)
            k = a.k_norm(a.k_proj(x).view(1, 1, kv, dim)).transpose(1, 2)
            v = a.v_proj(x).view(1, 1, kv, dim).transpose(1, 2)
            q = q * self.cos + rotate_half(q) * self.sin
            k = k * self.cos + rotate_half(k) * self.sin
            qg = q[0, :, 0].view(kv, heads // kv, dim)
            return h, (qg, k[0, :, 0], v[0, :, 0], a.scaling)

        # Warm up cuBLAS on the capture stream. There are 37 small captures,
        # all replayed once in order. Share scratch space and avoid emptying
        # the entire allocator cache between consecutive captures.
        stream = torch.cuda.Stream(device=dev)
        stream.wait_stream(self.stream)
        self.layers = []
        with torch.cuda.stream(stream):
            indices = range(len(m.layers) + 1)
            for _ in range(2):
                h = None
                for i in indices:
                    h, _qkv = stage(i, h)
            del h, _qkv
            stream.synchronize()
            pool = torch.cuda.graph_pool_handle()
            h = None
            for i in indices:
                graph = torch.cuda.CUDAGraph()
                graph.capture_begin(pool=pool)
                try:
                    h, qkv = stage(i, h)
                finally:
                    graph.capture_end()
                if qkv is None:
                    self.last, self.hidden = graph, h
                else:
                    # Retain the residual tensor: the next graph reads this
                    # exact address, even though Python never uses it again.
                    self.layers.append((graph, h, *qkv))
        self.stream.wait_stream(stream)


@torch.inference_mode()
def prepare(model):
    """Build or reuse the fixed-shape parts of one model's decode step."""
    plan = _plans.get(model)
    if plan is None:
        plan = _plans[model] = _Plan(model)
    if plan.stream != torch.cuda.current_stream():
        raise RuntimeError("Use the same CUDA stream as prepare() for serial replay")
    return plan


@torch.inference_mode()
def greedy_decode(
    model,
    tok,
    cache,
    context_length,
    first_token=None,
    last_token_id=None,
    max_new_tokens=64,
    eos_ids=None,
    attn_cb=None,
    force_ids=None,
):
    """Drop-in manual decoding with exactly the live GQA width at every step."""
    plan = prepare(model)
    dev = plan.token.device
    extra = max_new_tokens + 1 + len(force_ids or [])
    layers = []
    for (graph, _, q, k, v, scale), (keys, values, mask) in zip(plan.layers, cache, strict=True):
        _, heads, length, dim = keys.shape
        K = torch.empty((heads, length + extra, dim), device=dev, dtype=torch.bfloat16)
        V = torch.empty_like(K)
        K[:, :length] = keys[0]
        V[:, :length] = values[0]
        # Appended tokens are always visible. Future slots remain outside the
        # live view until filled, so their K/V contents cannot affect output.
        invalid = None
        if mask is not None:
            invalid = torch.zeros((heads, 1, length + extra), device=dev, dtype=torch.bool)
            invalid[:, 0, :length] = ~mask[0]
        layers.append((graph, q, k, v, scale, length, K, V, invalid))

    def step(pos, t):
        f = float(pos) * plan.inv_freq
        emb = torch.cat([f, f])
        plan.cos.copy_(emb.cos().to(torch.bfloat16))
        plan.sin.copy_(emb.sin().to(torch.bfloat16))
        for li, (graph, q, k, v, scale, length, K, V, invalid) in enumerate(layers):
            graph.replay()
            idx = length + t
            K[:, idx] = k
            V[:, idx] = v
            n = idx + 1
            # Padding n changes softmax and pV reduction order. Keep the two
            # matmuls, fp32 softmax, scale and dtype conversions as in reference.
            sc = torch.matmul(q, K[:, :n].transpose(1, 2)).float() * scale
            if invalid is not None:
                sc.masked_fill_(invalid[:, :, :n], float("-inf"))
            p = torch.softmax(sc, dim=-1)
            if attn_cb is not None:
                attn_cb(li, p)
            plan.o.copy_(torch.matmul(p.to(V.dtype), V[:, :n]))
        plan.last.replay()
        # Must stay outside capture. formal.py marks the end of the question
        # with an lm_head forward hook and counts all continuation calls.
        return model.lm_head(plan.hidden)[0, -1].float()

    eos_ids = set(eos_ids or [])
    out = []
    t = 0
    pos = context_length
    if force_ids:
        # One host transfer for the whole question. Each step still depends
        # on all preceding bf16 updates, including the earlier forced tokens.
        forced = torch.tensor(force_ids, device=dev, dtype=torch.long).view(-1, 1, 1)
        for tid in forced.unbind():
            plan.token.copy_(tid)
            logits = step(pos, t)
            pos += 1
            t += 1
        nxt = int(logits.argmax())
    elif first_token is None:
        plan.token.fill_(int(last_token_id))
        nxt = int(step(context_length - 1, t).argmax())
        t += 1
    else:
        nxt = int(first_token)
    for _ in range(max_new_tokens):
        if nxt in eos_ids:
            break
        out.append(nxt)
        if len(out) >= max_new_tokens:
            break
        plan.token.fill_(nxt)
        nxt = int(step(pos, t).argmax())
        pos += 1
        t += 1
    return out


@torch.inference_mode()
def check(model, tok, cache, context_length, **kwargs):
    """Run both paths before installing formal.py's timing hook.

    Compares the bytes entering and leaving lm_head and the resulting token IDs.
    Only for spot checks: retaining reference logits costs about 300 KiB/step
    with Qwen3-8B. Raises on the first mismatch instead of silently falling back.
    """
    if kwargs.get("attn_cb") is not None or model.lm_head._forward_hooks:
        raise ValueError("Run check() without callbacks or existing lm_head hooks")
    prepare(model)
    expected, errors = [], []

    def record(module, args, output):
        expected.append((args[0].clone(), output.clone()))

    def compare(module, args, output):
        i = len(errors)
        if i >= len(expected):
            raise AssertionError(f"Graph ran an extra step at {i}")
        h, scores = expected[i]
        errors.append(torch.stack([
            (a.view(torch.uint8) != b.view(torch.uint8)).any()
            for a, b in ((h, args[0]), (scores, output))
        ]))

    with model.lm_head.register_forward_hook(record):
        original = _reference(model, tok, cache, context_length, **kwargs)
    with model.lm_head.register_forward_hook(compare):
        actual = greedy_decode(model, tok, cache, context_length, **kwargs)
    if errors:
        bad = torch.stack(errors).nonzero().tolist()
        if bad:
            step, column = bad[0]
            field = ("hidden state", "logits")[column]
            raise AssertionError(f"Non-identical {field} at zero-based step {step}")
    if len(errors) != len(expected) or actual != original:
        raise AssertionError("Different step counts or generated token IDs")
    return {"steps": len(errors), "generated": len(actual), "bitwise_equal": True}
