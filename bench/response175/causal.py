"""Probe the actual future attention of an input. The token stream is never transmitted."""

from contextlib import ExitStack

import torch
from transformers import DynamicCache


def measure(obj, kv, ids):
    ids = ids.reshape(1, -1).cuda()
    n = ids.numel()
    cache = DynamicCache.from_legacy_cache(
        [(k[:, :, :-1], v[:, :, :-1]) for k, v in kv]
    )
    token = ids[:, -1:]
    samples = [[] for _ in kv]
    stops = obj.model.generation_config.eos_token_id
    stops = set(stops if isinstance(stops, (tuple, list)) else [stops])
    confidence = []
    with ExitStack() as stack:

        def hook(mod, args, kw, out):
            h = kw["hidden_states"]
            q = mod.q_norm(mod.q_proj(h).view(1, -1, 32, 128)).transpose(1, 2)
            co, si = kw["position_embeddings"]
            a, b = q.chunk(2, -1)
            q = q * co[:, None] + torch.cat((-b, a), -1) * si[:, None]
            samples[mod.layer_idx].append(q[0, :, 0])

        for layer in obj.model.model.layers:
            h = layer.self_attn.register_forward_hook(hook, with_kwargs=True)
            stack.callback(h.remove)
        for t in range(obj.steps):
            pos = token.new_tensor([n - 1 + t])
            out = obj.model(
                input_ids=token,
                past_key_values=cache,
                cache_position=pos,
                position_ids=pos[None],
                attention_mask={"full_attention": None},
                use_cache=True,
                logits_to_keep=1,
            )
            p = out.logits[0, -1].float().softmax(-1)
            confidence.append(p.amax().item())
            token = p.argmax().view(1, 1)
            if token.item() in stops:
                break
    width = len(samples[0])
    obs = []
    stats = []
    for i, group in enumerate(samples):
        q = torch.stack(group, 0).view(width, 8, 4, 128).transpose(0, 1).flatten(1, 2)
        k, v = cache.layers[i].keys[0], cache.layers[i].values[0]
        logits = (q @ k.transpose(1, 2)).float() / 128**0.5
        right = logits[:, :, n - 1 :]
        pos = torch.arange(width, device=q.device)
        right.masked_fill_(pos.repeat_interleave(4)[:, None] < pos[None, :], -torch.inf)
        att = logits.softmax(-1)
        peak = att[:, :, :n].amax(1)
        strength = v[:, :n].float().norm(dim=-1)
        stats.append(peak * strength / strength.mean().clamp_min(1e-8))
        obs.append((q, right.contiguous(), v[:, n - 1 :].clone(), att.bfloat16() @ v))
    return torch.stack(stats), obs, confidence


def fit(layers, obs):
    records = []
    for (k, v, _), (q, right, end, target) in zip(layers, obs):
        logits = (q @ k[0, :, :-1].transpose(1, 2)).float() / 128**0.5
        prob = torch.cat([logits, right], -1).softmax(-1)
        resid = (
            target.float()
            - (prob.bfloat16() @ torch.cat([v[0, :, :-1], end], 1)).float()
        )
        a = prob[:, :, : k.size(2) - 1]
        design = torch.cat([a[:, :, :4], a[:, :, 4:-3].sum(-1, True), a[:, :, -3:]], 2)
        records.append((design, resid))
    return records


def solve(records, ridge):
    a, err = (torch.stack(t) for t in zip(*records))
    step = torch.arange(a.size(2), device=a.device) // 4
    w = torch.where(step < 2, 1.0, 0.15 / (step.float() - 1).clamp_min(1.0))
    at = (a * w[:, None]).transpose(-1, -2)
    mat = at @ a + torch.eye(8, device=a.device) * ridge
    return torch.linalg.solve_ex(mat, at @ err)[0]


def modify(layers, delta):
    result = []
    for (k, v, m), dv in zip(layers, delta):
        v2 = v.clone()
        v2[0, :, :4] = (v[0, :, :4].float() + dv[:, :4]).bfloat16()
        v2[0, :, 4:-4] = (v[0, :, 4:-4].float() + dv[:, 4:5]).bfloat16()
        v2[0, :, -4:-1] = (v[0, :, -4:-1].float() + dv[:, 5:]).bfloat16()
        result.append((k, v2, m))
    return result
