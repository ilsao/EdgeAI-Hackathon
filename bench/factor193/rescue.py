"""Extra compression-only attention regression on the earliest loss of greedy agreement."""

import torch

replay_state = feedback = sweep = replay_prefix = add_delta = None


def weighted(layers, obs, count, gain):
    bases = []
    errs = []
    rows = []
    for (k, v, _), (q, right, end, y) in zip(layers, obs):
        n = k.size(2) - 1
        a = (q @ k[0, :, :n].transpose(1, 2)).float() / 128**0.5
        p = torch.cat([a, right], -1).softmax(-1)
        err = y.float() - (p.bfloat16() @ torch.cat([v[0, :, :n], end], 1)).float()
        t = torch.arange(q.size(1), device="cuda") // 4
        w = gain[t]
        a = p[:, :, :n] * w[:, None]
        energy = a.square().sum(1)
        idx = energy.topk(max(count * 4, 64), dim=1).indices
        bases.append(a.gather(-1, idx[:, None].expand(-1, a.size(1), -1)))
        errs.append(err * w[:, None])
        rows.append(idx)
    return torch.cat(bases), torch.cat(errs), torch.stack(rows)


def recover_prefix(model, rec, full, tokens, labels, chosen, best, count, reference):
    # Regress attention outputs at the first error and earlier uncertain positions.
    if count < 6 or best < 0 or best >= len(labels):
        return chosen, best
    at = torch.arange(len(labels), device=tokens.device)
    gap = reference.topk(2, dim=-1).values
    uncertain = (gap[:, 1] - gap[:, 0]).exp().clamp(0, 1)
    nearby = torch.exp(-0.65 * (at - best).abs())
    base = (at + 1).float().pow(-0.18)
    focus = base * (0.45 + 0.8 * uncertain + 2.5 * nearby).sqrt()
    a = weighted(rec, full, count, focus)
    provisional = add_delta([(k, v.clone(), m) for k, v, m in rec], chosen)
    student = replay_state(model, provisional, tokens, full)
    del provisional
    b = weighted(rec, student, count, focus)
    # Compare two teacher designs and a refit using the reconstructed queries.
    z = weighted(
        rec, full, count, base * (0.25 + uncertain + 3.5 * (at == best)).sqrt()
    )
    targets = [(a, 5e-6), (b, 2e-5), (z, 1e-6)]
    budget = 144
    for state, ridge in targets:
        if budget <= best or best == len(labels):
            break
        correction = feedback(state, count, ridge)
        correction = sweep(rec, state, correction, ridge)
        live = add_delta([(k, v.clone(), m) for k, v, m in rec], correction)
        length = replay_prefix(model, live, tokens, labels, budget)
        budget -= length + 1
        if length > best:
            chosen, best = correction, length
        del live
    return chosen, best


def install(obj):
    g = obj.finalize.__globals__
    globals().update(
        {
            k: g[k]
            for k in ("replay_state", "feedback", "sweep", "replay_prefix", "add_delta")
        }
    )
    select = g["choose_direct"]

    def rerank(model, rec, full, obs, pair, teacher, count, ops):
        block, n = select(model, rec, full, obs, pair, teacher, count, ops)
        return recover_prefix(
            model, rec, full, pair[0], pair[1].tolist(), block, n, count, teacher[0]
        )

    g["choose_direct"] = rerank
