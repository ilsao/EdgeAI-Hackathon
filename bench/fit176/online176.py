"""Candidate selection inside compression. Only model-generated probe inputs."""

from contextlib import ExitStack

import torch
from solve176 import continuation_fit
from transformers import DynamicCache
from wire176 import add_delta


def measure(obj, kv, ids, extend):
    ids = ids.reshape(1, -1).cuda()
    n = ids.numel()
    cache = DynamicCache.from_legacy_cache(
        [(k[:, :, :-1], v[:, :, :-1]) for k, v in kv]
    )
    token = ids[:, -1:]
    # Continuation probes are transient. The packet stores only quantized KV residuals.
    tokens = []
    samples = [[] for _ in kv]
    stops = obj.model.generation_config.eos_token_id
    stops = set(stops if isinstance(stops, (tuple, list)) else [stops])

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
        for t in range(32 if extend else obj.steps):
            tokens.append(token)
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

            token = p.argmax().view(1, 1)
            if token.item() in stops:
                break

    def capture(width):

        obs = []
        stats = []
        for i, group in enumerate(samples):
            q = (
                torch.stack(group[:width], 0)
                .view(width, 8, 4, 128)
                .transpose(0, 1)
                .flatten(1, 2)
            )
            k, v = cache.layers[i].keys[0], cache.layers[i].values[0]
            k, v = k[:, : n - 1 + width], v[:, : n - 1 + width]
            logits = (q @ k.transpose(1, 2)).float() / 128**0.5
            right = logits[:, :, n - 1 :]
            pos = torch.arange(width, device=q.device)
            right.masked_fill_(
                pos.repeat_interleave(4)[:, None] < pos[None, :], -torch.inf
            )
            att = logits.softmax(-1)
            peak = att[:, :, :n].amax(1)
            strength = v[:, :n].float().norm(dim=-1)
            stats.append(peak * strength / strength.mean().clamp_min(1e-8))
            obs.append(
                (q, right.contiguous(), v[:, n - 1 :].clone(), att.bfloat16() @ v)
            )
        return torch.stack(stats), obs

    width = len(samples[0])
    peaks, obs = capture(min(width, obj.steps))
    full = obs if width <= obj.steps else capture(width)[1]
    return peaks, obs, full, torch.cat(tokens, dim=1)


def local_logits(model, kv, tokens):
    cache = DynamicCache.from_legacy_cache(
        [(p[0][:, :, :-1], p[1][:, :, :-1]) for p in kv]
    )
    out = model(
        input_ids=tokens,
        past_key_values=cache,
        use_cache=True,
        logits_to_keep=tokens.size(1),
    )
    return out.logits[0].float().log_softmax(-1)


def fit_cost(model, layers, tokens, goal):
    pred = local_logits(model, layers, tokens)
    kl = (goal.exp() * (goal - pred)).sum(1)
    missed = (goal.argmax(1) != pred.argmax(1)).float()
    err = kl + 0.15 * missed
    return (0.35 * err[:4].mean() + 0.65 * err.mean()).item()


def online_fit(obj, kv, layers, tokens, obs, full, count):
    # Compare candidate V updates by replaying the same inputs at the same positions.
    goal = local_logits(obj.model, kv, tokens)
    best = fit_cost(obj.model, layers, tokens, goal)
    result = None
    choices = [(full, 5e-5, 0.5), (full, 1e-5, 1.5), (obs, 3e-4, 0.5), (obs, 4e-5, 2.0)]
    for probe, ridge, exponent in choices:
        block = continuation_fit(layers, probe, count, ridge, exponent)
        trial = add_delta([(k, v.clone(), m) for k, v, m in layers], block)
        loss = fit_cost(obj.model, trial, tokens, goal)
        del trial
        if loss < best:
            result, best = block, loss
    return result
