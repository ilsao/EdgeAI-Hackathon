"""Shared harness code: model loading, prefill with observe hooks, weight
poisoning for decompress, and a greedy decode loop that supports per-layer
cache lengths and per-head masks."""
import importlib.util
import io
import json
import os
import sys
import time

import torch
import torch.nn.functional as F

MODEL_ID = os.environ.get("KV_MODEL", "Qwen/Qwen3-8B")
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def load_model():
    from transformers import AutoModelForCausalLM, AutoTokenizer
    tok = AutoTokenizer.from_pretrained(MODEL_ID)
    model = AutoModelForCausalLM.from_pretrained(
        MODEL_ID, dtype=torch.bfloat16, device_map="cuda", attn_implementation="sdpa"
    )
    model.eval()
    return model, tok


def load_compressor_module(path):
    path = os.path.abspath(path)
    name = "compress_" + str(abs(hash(path)))
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


def build_prompt_ids(tok, prompt):
    msgs = [{"role": "user", "content": prompt}]
    text = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True,
                                   enable_thinking=False)
    return tok(text, return_tensors="pt", add_special_tokens=False).input_ids


def load_jsonl(path):
    with open(path) as f:
        return [json.loads(l) for l in f if l.strip()]


def sync():
    torch.cuda.synchronize()
    return time.perf_counter()


# ---------------------------------------------------------------- RoPE utils
def rotate_half(x):
    x1, x2 = x.chunk(2, dim=-1)
    return torch.cat((-x2, x1), dim=-1)


# ---------------------------------------------------------------- prefill
@torch.no_grad()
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
                compressor.observe_prefill(li, hs.clone(), q.contiguous(), k.contiguous(), v.contiguous())
        return hook

    try:
        for i, layer in enumerate(layers):
            handles.append(layer.self_attn.register_forward_hook(make_hook(i), with_kwargs=True))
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


# ---------------------------------------------------------------- poisoning
class PoisonModel:
    """Context manager: replace every parameter/buffer with an empty tensor and
    make every module forward raise. Restores everything on exit."""

    def __init__(self, model):
        self.model = model

    def __enter__(self):
        self.saved = {}
        for name, p in self.model.named_parameters():
            self.saved[("p", name)] = p.data
            p.data = torch.empty(0, dtype=p.dtype, device=p.device)
        for mname, m in self.model.named_modules():
            for bname, b in list(m._buffers.items()):
                if b is not None:
                    self.saved[("b", mname, bname)] = b
                    m._buffers[bname] = torch.empty(0, dtype=b.dtype, device=b.device)
        self.handles = []

        def boom(mod, args, kwargs=None):
            raise RuntimeError("decompress called a model submodule")

        for m in self.model.modules():
            self.handles.append(m.register_forward_pre_hook(boom))
        return self

    def __exit__(self, *exc):
        for h in self.handles:
            h.remove()
        params = dict(self.model.named_parameters())
        mods = dict(self.model.named_modules())
        for key, t in self.saved.items():
            if key[0] == "p":
                params[key[1]].data = t
            else:
                mods[key[1]]._buffers[key[2]] = t
        self.saved = None
        return False


# ---------------------------------------------------------------- validate
def validate_decompressed(out, S, n_layers=36, n_kv=8, hd=128):
    assert isinstance(out, (list, tuple)) and len(out) == n_layers, "need 36 layers"
    norm = []
    for i, item in enumerate(out):
        assert len(item) in (2, 3), f"layer {i}: need (k,v) or (k,v,mask)"
        k, v = item[0], item[1]
        mask = item[2] if len(item) == 3 else None
        assert k.dim() == 4 and k.shape[0] == 1 and k.shape[1] == n_kv and k.shape[3] == hd, f"layer {i}: k shape {tuple(k.shape)}"
        assert v.shape == k.shape, f"layer {i}: v shape {tuple(v.shape)} != k {tuple(k.shape)}"
        L = k.shape[2]
        assert 1 <= L <= S, f"layer {i}: L={L} not in [1,{S}]"
        if mask is not None:
            assert mask.dtype == torch.bool and tuple(mask.shape) == (1, n_kv, L), f"layer {i}: mask {mask.dtype} {tuple(mask.shape)}"
            assert bool(mask.any(-1).all()), f"layer {i}: a head has no visible position"
        assert torch.isfinite(k.float()).all() and torch.isfinite(v.float()).all(), f"layer {i}: non-finite"
        norm.append((k.to(torch.bfloat16).cuda(), v.to(torch.bfloat16).cuda(),
                     None if mask is None else mask.cuda()))
    return norm


# ---------------------------------------------------------------- decode
@torch.no_grad()
def greedy_decode(model, tok, cache, context_length, first_token=None, last_token_id=None,
                  max_new_tokens=64, eos_ids=None, attn_cb=None, force_ids=None):
    """cache: list of (k, v, mask|None) per layer, k/v [1,8,L,128] post-RoPE.
    Mode A (first_token given): first token = argmax of the full-prefill logits.
    Mode B (last_token_id given): re-run last prompt token at position
    context_length-1 against the compressed cache to get the first token.
    Mode C (force_ids given): the question arrives after compression: feed these
    prompt tokens one by one from position context_length, then generate.
    attn_cb(layer_idx, probs): optional, probs [8 kv heads, 4, n] fp32 attention of
    the current decode step over [cached L positions + generated tokens]."""
    if force_ids is not None and os.environ.get("HARNESS_DECODE") == "hf":
        return greedy_decode_hf(model, cache, context_length, force_ids, max_new_tokens, eos_ids)
    m = model.model
    cfg = model.config
    n_heads, n_kv, hd = cfg.num_attention_heads, cfg.num_key_value_heads, cfg.head_dim
    grp = n_heads // n_kv
    dev = "cuda"
    extra = max_new_tokens + 1 + len(force_ids or [])
    Ks, Vs, Ms, Ls = [], [], [], []
    for k, v, mask in cache:
        L = k.shape[2]
        K = torch.zeros(1, n_kv, L + extra, hd, dtype=torch.bfloat16, device=dev)
        V = torch.zeros_like(K)
        K[:, :, :L] = k
        V[:, :, :L] = v
        M = torch.zeros(1, n_kv, L + extra, dtype=torch.bool, device=dev)
        # HARNESS_IGNORE_MASK=1 simulates a grader that ignores the returned mask
        ignore = os.environ.get("HARNESS_IGNORE_MASK") == "1"
        M[:, :, :L] = True if (mask is None or ignore) else mask
        Ks.append(K); Vs.append(V); Ms.append(M); Ls.append(L)

    inv_freq = 1.0 / (cfg.rope_theta ** (torch.arange(0, hd, 2, dtype=torch.float32, device=dev) / hd))

    def rope(pos):
        f = pos * inv_freq
        emb = torch.cat([f, f])
        return emb.cos().to(torch.bfloat16), emb.sin().to(torch.bfloat16)

    def step(token_id, pos, t):
        h = m.embed_tokens(torch.tensor([[token_id]], device=dev))
        cos, sin = rope(float(pos))
        for li, layer in enumerate(m.layers):
            a = layer.self_attn
            x = layer.input_layernorm(h)
            q = a.q_norm(a.q_proj(x).view(1, 1, n_heads, hd)).transpose(1, 2)
            k = a.k_norm(a.k_proj(x).view(1, 1, n_kv, hd)).transpose(1, 2)
            v = a.v_proj(x).view(1, 1, n_kv, hd).transpose(1, 2)
            q = q * cos + rotate_half(q) * sin
            k = k * cos + rotate_half(k) * sin
            idx = Ls[li] + t
            Ks[li][:, :, idx] = k[:, :, 0]
            Vs[li][:, :, idx] = v[:, :, 0]
            Ms[li][:, :, idx] = True
            n = idx + 1
            # Manual GQA attention for a single query. (SDPA with a bool mask picks
            # the cuDNN backend, which NVRTC-compiles a kernel per sequence length.)
            K = Ks[li][0, :, :n]                       # [8, n, 128]
            V = Vs[li][0, :, :n]
            qg = q[0, :, 0].view(n_kv, grp, hd)        # query head h -> kv head h // grp
            sc = torch.matmul(qg, K.transpose(1, 2)).float() * a.scaling   # [8, 4, n]
            sc.masked_fill_(~Ms[li][0, :, None, :n], float("-inf"))
            p = torch.softmax(sc, dim=-1)
            if attn_cb is not None:
                attn_cb(li, p)
            p = p.to(V.dtype)
            o = torch.matmul(p, V)                     # [8, 4, 128]
            o = a.o_proj(o.reshape(1, 1, -1))
            h = h + o
            h = h + layer.mlp(layer.post_attention_layernorm(h))
        h = m.norm(h)
        return model.lm_head(h)[0, -1].float()

    eos_ids = set(eos_ids or [])
    out = []
    t = 0
    pos = context_length
    if force_ids:
        for tid in force_ids:
            logits = step(int(tid), pos, t)
            pos += 1
            t += 1
        nxt = int(logits.argmax())
    elif first_token is None:
        nxt = int(step(last_token_id, context_length - 1, t).argmax())
        t += 1
    else:
        nxt = int(first_token)
    for _ in range(max_new_tokens):
        if nxt in eos_ids:
            break
        out.append(nxt)
        if len(out) >= max_new_tokens:
            break
        nxt = int(step(nxt, pos, t).argmax())
        pos += 1
        t += 1
    return out


def eos_token_ids(model, tok):
    ids = set()
    g = getattr(model, "generation_config", None)
    if g is not None and g.eos_token_id is not None:
        e = g.eos_token_id
        ids.update(e if isinstance(e, (list, tuple)) else [e])
    if tok.eos_token_id is not None:
        ids.add(tok.eos_token_id)
    for t in ("<|im_end|>", "<|endoftext|>"):
        i = tok.convert_tokens_to_ids(t)
        if isinstance(i, int) and i >= 0:
            ids.add(i)
    return ids


def serialized_size(obj):
    buf = io.BytesIO()
    torch.save(obj, buf)
    return buf.tell(), buf.getvalue()


def original_kv_bytes(S):
    return S * 147456


_LB_RAW = {}


def question_split(tok, ex):
    """Token index where the question part of a LongBench prompt starts (everything
    after {context} in the template: instruction tail, question, chat-template end).
    Returns (ids [1,S], split)."""
    sys.path.insert(0, os.path.join(ROOT, "data"))
    import build_eval  # noqa: E402
    ds = ex["task"]
    if "q_cut" in ex or ds not in build_eval.LB_PROMPTS:
        # synthetic RULER-style prompt: "<instruction>\n\n<context>\n\n<question>"
        prompt = ex["prompt"]
        cut = ex["q_cut"] if "q_cut" in ex else prompt.rindex("\n\n") + 2
        text = tok.apply_chat_template([{"role": "user", "content": prompt}], tokenize=False,
                                       add_generation_prompt=True, enable_thinking=False)
        base = text.find(prompt)
        enc = tok(text, add_special_tokens=False, return_offsets_mapping=True)
        split = next(i for i, (a, b) in enumerate(enc["offset_mapping"]) if a >= base + cut)
        return torch.tensor([enc["input_ids"]]), split
    tmpl = build_eval.LB_PROMPTS[ds][0]
    if ds not in _LB_RAW:
        d = {}
        for fn in (ds + ".jsonl", ds + "_e.jsonl"):
            fp = os.path.join(build_eval.LB, fn)
            if os.path.exists(fp):
                for line in open(fp):
                    r = json.loads(line)
                    d.setdefault(r["_id"], r)
        _LB_RAW[ds] = d
    raw = _LB_RAW[ds][ex["lb_id"]]
    after = tmpl.split("{context}")[1].format(input=raw["input"])
    prompt = ex["prompt"]
    assert prompt.endswith(after), ex["id"]
    cut = len(prompt) - len(after)
    text = tok.apply_chat_template([{"role": "user", "content": prompt}], tokenize=False,
                                   add_generation_prompt=True, enable_thinking=False)
    base = text.find(prompt)
    enc = tok(text, add_special_tokens=False, return_offsets_mapping=True)
    split = next(i for i, (a, b) in enumerate(enc["offset_mapping"]) if a >= base + cut)
    ids = torch.tensor([enc["input_ids"]])
    assert torch.equal(ids, build_prompt_ids(tok, prompt))
    return ids, split


_HF_MASKS = {}


def _hf_mask_attention(module, query, key, value, attention_mask, dropout=0.0, scaling=None, **kw):
    """bf16 SDPA with the per-(layer, KV head) cache mask of the returned cache plus a
    causal mask over the tokens appended after it; KV head h serves query heads 4h..4h+3."""
    import torch.nn.functional as F
    cm = _HF_MASKS[module.layer_idx]                       # bool [8, L]
    nkv, L = cm.shape
    grp = query.shape[1] // nkv
    q, n = query.shape[2], key.shape[2]
    new = n - L                                            # appended tokens so far, incl. this chunk
    j = torch.arange(new, device=key.device)
    i = torch.arange(q, device=key.device) + (new - q)
    tail = (j[None, :] <= i[:, None])                      # [q, new]
    mk = torch.cat([cm[:, None, :].expand(nkv, q, L), tail[None].expand(nkv, q, new)], -1)
    mk = mk.repeat_interleave(grp, 0)[None]                # [1, 32, q, n]
    k = key.repeat_interleave(grp, 1)
    v = value.repeat_interleave(grp, 1)
    o = F.scaled_dot_product_attention(query, k, v, attn_mask=mk, scale=scaling)
    return o.transpose(1, 2).contiguous(), None


@torch.no_grad()
def greedy_decode_hf(model, cache, context_length, force_ids, max_new_tokens, eos_ids):
    """Grader-like decode: the deferred prompt is fed as ONE chunk through the HF model
    (bf16 SDPA, per-head masks), then greedy decoding token by token. Needs equal L
    for all layers (cache returned at full length)."""
    from transformers import AttentionInterface, DynamicCache
    AttentionInterface.register("hfmask", _hf_mask_attention)
    Ls = {int(k.shape[2]) for k, _, _ in cache}
    assert len(Ls) == 1, "HF decode path needs the same L in every layer"
    L = Ls.pop()
    _HF_MASKS.clear()
    for li, (k, v, mask) in enumerate(cache):
        _HF_MASKS[li] = (torch.ones(k.shape[1], L, dtype=torch.bool, device=k.device)
                         if mask is None else mask[0].bool())
    dc = DynamicCache(ddp_cache_data=[(k.clone(), v.clone()) for k, v, _ in cache])
    old = model.config._attn_implementation
    model.config._attn_implementation = "hfmask"
    for mod in model.modules():
        if hasattr(mod, "config") and mod.config is not model.config and hasattr(mod.config, "_attn_implementation"):
            mod.config._attn_implementation = "hfmask"
    out = []
    try:
        ids = torch.tensor([force_ids], device="cuda")
        pos = context_length
        for _ in range(max_new_tokens):
            n = ids.shape[1]
            pid = torch.arange(pos, pos + n, device="cuda")[None]
            cp = torch.arange(L + (pos - context_length), L + (pos - context_length) + n, device="cuda")
            logits = model(input_ids=ids, past_key_values=dc, position_ids=pid, cache_position=cp,
                           use_cache=True).logits[0, -1]
            pos += n
            t = int(logits.argmax())
            if eos_ids and t in eos_ids:
                break
            out.append(t)
            ids = torch.tensor([[t]], device="cuda")
    finally:
        model.config._attn_implementation = old
        for mod in model.modules():
            if hasattr(mod, "config") and mod.config is not model.config and hasattr(mod.config, "_attn_implementation"):
                mod.config._attn_implementation = old
        _HF_MASKS.clear()
    return out
