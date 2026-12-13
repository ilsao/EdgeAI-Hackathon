"""Study a second correction evaluated at the reconstructed cache, on dev only."""

from contextlib import ExitStack

import torch
from transformers import DynamicCache

design = feedback = sweep = add_delta = exact_step = replay_prefix = None


def replay_state(model, layers, tokens, teacher):
    # Replay the provisional reconstruction in a causal batch. Each layer now
    # sees the hidden states produced by quantized layers below it.
    n = layers[0][0].size(2) - 1
    width = tokens.size(1)
    cache = DynamicCache.from_legacy_cache(
        [(p[0][:, :, :n], p[1][:, :, :n]) for p in layers]
    )
    samples = []
    index = torch.arange(width, device=tokens.device)
    causal = index.repeat_interleave(4)[:, None] < index[None, :]
    with ExitStack() as stack:

        def observe(module, args, kw, _out):
            i = module.layer_idx
            h = kw["hidden_states"]
            q = module.q_norm(module.q_proj(h).view(1, -1, 32, 128)).transpose(1, 2)
            co, si = kw["position_embeddings"]
            a, b = q.chunk(2, -1)
            q = q * co[:, None] + torch.cat((-b, a), -1) * si[:, None]
            q = (
                q[0]
                .transpose(0, 1)
                .reshape(width, 8, 4, 128)
                .transpose(0, 1)
                .flatten(1, 2)
            )
            k = cache.layers[i].keys[0, :, n:]
            right = (q @ k.transpose(1, 2)).float() / 128**0.5
            right.masked_fill_(causal, -torch.inf)
            samples.append(
                (q, right, cache.layers[i].values[0, :, n:].clone(), teacher[i][-1])
            )

        for layer in model.model.layers:
            h = layer.self_attn.register_forward_hook(observe, with_kwargs=True)
            stack.callback(h.remove)
        model.model(input_ids=tokens, past_key_values=cache, use_cache=True)
    return samples


def cascades(model, rec, tokens, full, count):
    reserve = max(4, count // 3)
    primary = count - reserve
    state = design(rec, full, primary, 0.65)
    first = sweep(rec, state, feedback(state, primary, 4e-6), 4e-6)
    trial = add_delta([(k, v.clone(), m) for k, v, m in rec], first)
    student = replay_state(model, trial, tokens, full)
    for obs, ridge in [(full, 2e-6), (student, 1.0e-5)]:
        state = design(trial, obs, reserve, 0.8)
        second = feedback(state, reserve, ridge)
        yield (first, second)


def choose_direct(model, rec, full, obs, pair, teacher, count, ops):
    local_logits, add_delta, continuation_fit = ops
    tokens, labels = pair
    goal, first = teacher
    ranked = []

    def score(block):
        cand = add_delta([(k, v.clone(), m) for k, v, m in rec], block)
        y = local_logits(model, cand, tokens)
        first_y = exact_step(model, cand, tokens)
        dist = (goal.exp() * (goal - y)).sum(1)
        gap = (first.exp() * (first - first_y)).sum()
        label = (first.argmax() != first_y.argmax()).float()
        err = dist + 0.12 * (labels != y.argmax(1)).float()
        rank = (
            0.20 * err[:4].mean()
            + 0.35 * err[:24].mean()
            + 0.45 * err.mean()
            + 0.12 * gap
            + label
        )
        ranked.append((float(rank), block))

    score(None)
    if count:
        w = min(32, tokens.size(1))
        short = [
            (q[:, : 4 * w], r[:, : 4 * w, :w], v[:, :w], y[:, : 4 * w])
            for q, r, v, y in full
        ]
        for probe, ridge, emph in [(full, 5e-5, 0.5), (obs, 3e-4, 0.5)]:
            score(continuation_fit(rec, probe, count, ridge, emph))
        for width, ridge, emph in [
            (full, 3e-5, 0.4),
            (full, 4e-6, 0.65),
            (full, 1e-6, 1.5),
            (short, 4e-6, 0.65),
            (short, 1e-6, 1.5),
            (obs, 1e-5, 2.2),
        ]:
            state = design(rec, width, count, emph)
            block = feedback(state, count, ridge)
            score(block)
            if width is full and ridge <= 4e-6:
                score(sweep(rec, state, block, ridge))
    if count >= 12:
        for both in cascades(model, rec, tokens, full, count):
            score(both)
    ranked.sort(key=lambda item: item[0])
    # The model's own forecasts are disposable. Only a sparse block of value residuals is returned.
    labels = labels.tolist()
    budget = 128
    best = -1
    result = None
    for _loss, block in ranked:
        if budget <= best or best == len(labels):
            break
        layers = add_delta([(k, v.clone(), m) for k, v, m in rec], block)
        length = replay_prefix(model, layers, tokens, labels, budget)
        del layers
        budget -= length + 1
        if length > best:
            result, best = block, length
    return result, best


def install(obj):
    g = obj.finalize.__globals__
    globals().update(
        {
            k: g[k]
            for k in ("design", "feedback", "sweep", "exact_step", "replay_prefix")
        }
    )
    apply, pack, unpack = (g[k] for k in ("add_delta", "block_pack", "block_unpack"))

    def add_delta(layers, block, alpha=1.0):
        if block is not None and len(block) == 2:
            return apply(apply(layers, block[0], alpha), block[1], alpha)
        return apply(layers, block, alpha)

    def block_pack(block):
        return (
            tuple(pack(b) for b in block)
            if block is not None and len(block) == 2
            else pack(block)
        )

    def block_unpack(block):
        return (
            tuple(unpack(b) for b in block)
            if block is not None and len(block) == 2
            else unpack(block)
        )

    globals()["add_delta"] = add_delta
    g.update(
        choose_direct=choose_direct,
        add_delta=add_delta,
        block_pack=block_pack,
        block_unpack=block_unpack,
    )
