"""Spend fewer bytes on low-priority PQ codes for prompts that can be answered now."""

import sys

import torch
from ans185 import wire185
from direct185 import cap
from panel176 import size
from pilot185 import trial
from pursuit185 import design, pursue
from shared185 import f
from smoke185 import setup
from transformers import DynamicCache


def exact_step(model, layers, tokens):
    pairs = [(item[0][:, :, :-1], item[1][:, :, :-1]) for item in layers]
    cache = DynamicCache.from_legacy_cache(pairs)
    n = pairs[0][0].size(2)
    pos = tokens.new_tensor([n])
    mask = torch.ones((1, 32, 1, n + 1), device=tokens.device, dtype=torch.bool)
    out = model(
        input_ids=tokens[:, :1],
        past_key_values=cache,
        cache_position=pos,
        position_ids=pos[None],
        attention_mask={"full_attention": mask},
        use_cache=True,
        logits_to_keep=1,
    )
    return out.logits[0, 0].float().log_softmax(-1)


def estimate_teacher(model, kv, tokens, local_logits):
    return local_logits(model, kv, tokens), exact_step(model, kv, tokens)


def choose_direct(model, rec, full, obs, tokens, teacher, count, ops):
    local_logits, encode_delta, add_delta, continuation_fit = ops
    goal, first = teacher

    def score(block):
        cand = add_delta([(k, v.clone(), m) for k, v, m in rec], block)
        y = local_logits(model, cand, tokens)
        first_y = exact_step(model, cand, tokens)
        dist = (goal.exp() * (goal - y)).sum(1)
        gap = (first.exp() * (first - first_y)).sum()
        label = (first.argmax() != first_y.argmax()).float()
        err = dist + 0.15 * (goal.argmax(1) != y.argmax(1)).float()
        # Optimize for the actual single-token query and the rest of the parallel replay.
        loss = 0.22 * err[:4].mean() + 0.63 * err.mean() + 0.15 * gap + 0.20 * label
        return float(loss)

    best = score(None)
    result = None
    if count:
        for probe, ridge, emph in [(full, 5e-5, 0.5), (obs, 3.0e-4, 0.5)]:
            cand = continuation_fit(rec, probe, count, ridge, emph)
            cost = score(cand)
            if cost < best:
                result, best = cand, cost
        for width, ridge, emph in [
            (full, 3e-5, 0.4),
            (full, 4e-6, 0.65),
            (full, 1e-6, 1.5),
            (obs, 1e-5, 2.2),
        ]:
            cand = pursue(design(rec, width, count, emph), count, ridge, encode_delta)
            cost = score(cand)
            if cost < best:
                result, best = cand, cost
    return result, best


def variants(obj, kit, kv, q, ids, rec, row):
    glob = obj.encode_packet.__globals__
    ops = [
        glob[x]
        for x in ("local_logits", "encode_delta", "add_delta", "continuation_fit")
    ]
    _, obs, full, tokens = glob["measure"](obj, kv, ids, True)
    teacher = estimate_teacher(obj.model, kv, tokens, ops[0])
    saved = obj.importance
    obj.importance = lambda *args: row["scores"].cuda()
    scores, side, residual = obj.prepare(kv, q, {"input_ids": ids})
    obj.importance = saved
    saved = obj.reclaimed
    n = ids.numel()
    for label, reserve in [("keep", 0), ("mid", 38), ("more", 78)]:
        start = f.seconds()
        obj.reclaimed = saved - reserve
        if reserve:
            core = obj.allocate(
                kv,
                scores,
                side,
                residual,
                row["peaks"].cuda(),
                row["budget"],
                row["weight"],
                False,
            )
            data = obj.finalize(kv, core, obs, row["weight"])
        else:
            data = obj.inner_packet(row["packet"])
        wire = wire185(obj, data)
        count = cap(n, wire)
        if count < 3:
            core = obj.allocate(
                kv,
                scores,
                side,
                residual,
                row["peaks"].cuda(),
                row["budget"],
                row["weight"],
                True,
            )
            data = obj.finalize(kv, core, obs, row["weight"])
            wire = wire185(obj, data)
            count = cap(n, wire)
        restored = obj.recover(data)
        block, cost = choose_direct(
            obj.model, restored, full, obs, tokens, teacher, count, ops
        )
        adjusted = ops[2](restored, block)
        yield (
            label,
            adjusted,
            size((wire, block)),
            {"count": count, "loss": cost, "time": f.seconds() - start},
        )
        del restored, adjusted
    obj.reclaimed = saved


def run():
    trial(sys.argv[2], sys.argv[3], int(sys.argv[4]), "direct", variants, setup)
