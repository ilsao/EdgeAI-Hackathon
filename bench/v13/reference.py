"""Manual GQA and string metrics adapted from exp/dxnn1u.
https://github.com/ilsao/EdgeAI-Hackathon/tree/11033b57f74cf15ef73c2ad68400e3e7c40db18f/harness
From lib.py and score.py. Only manual decoding with original masks is enabled.
"""

import re
import string
from collections import Counter
import torch


def rotate_half(x):
    x1, x2 = x.chunk(2, dim=-1)
    return torch.cat((-x2, x1), dim=-1)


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
    """cache: list of (k, v, mask|None) per layer, k/v [1,8,L,128] post-RoPE.
    Mode A (first_token given): first token = argmax of the full-prefill logits.
    Mode B (last_token_id given): re-run last prompt token at position
    context_length-1 against the compressed cache to get the first token.
    Mode C (force_ids given): the question arrives after compression: feed these
    prompt tokens one by one from position context_length, then generate.
    attn_cb(layer_idx, probs): optional, probs [8 kv heads, 4, n] fp32 attention of
    the current decode step over [cached L positions + generated tokens]."""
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
        ignore = False
        M[:, :, :L] = True if (mask is None or ignore) else mask
        Ks.append(K)
        Vs.append(V)
        Ms.append(M)
        Ls.append(L)

    inv_freq = 1.0 / (
        cfg.rope_theta ** (torch.arange(0, hd, 2, dtype=torch.float32, device=dev) / hd)
    )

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
            K = Ks[li][0, :, :n]  # [8, n, 128]
            V = Vs[li][0, :, :n]
            qg = q[0, :, 0].view(n_kv, grp, hd)  # query head h -> kv head h // grp
            sc = torch.matmul(qg, K.transpose(1, 2)).float() * a.scaling  # [8, 4, n]
            sc.masked_fill_(~Ms[li][0, :, None, :n], float("-inf"))
            p = torch.softmax(sc, dim=-1)
            if attn_cb is not None:
                attn_cb(li, p)
            p = p.to(V.dtype)
            o = torch.matmul(p, V)  # [8, 4, 128]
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


def norm(s):
    return " ".join(s.strip().lower().split())


def exact(out, answers):
    return float(any(norm(out) == norm(a) for a in answers))


def contains(out, answers):
    return float(any(norm(a) in norm(out) for a in answers))


def _lbnorm(s):
    s = "".join(ch for ch in s.lower() if ch not in set(string.punctuation))
    return " ".join(re.sub(r"\b(a|an|the)\b", " ", s).split())


def f1(out, answers):
    """LongBench qa_f1 (token F1 after lower/punct/article normalization), max over answers."""
    best = 0.0
    p = _lbnorm(out).split()
    for a in answers:
        g = _lbnorm(a).split()
        c = sum((Counter(p) & Counter(g)).values())
        if c:
            best = max(best, 2 * c / (len(p) + len(g)))
    return best


def scores(text, refs):
    return {fn.__name__: fn(text, refs) for fn in (contains, exact, f1)}
