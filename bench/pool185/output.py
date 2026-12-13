"""Test online packet choice by bounded autoregressive replay. Only fixed dev data."""

import json
import sys

import splits
import torch
from continuation import complete_batched
from panel176 import items, load, size
from pooldev import HERE, read, result
from shared185 import f, folder
from trade185 import codec, scores_row
from transformers import DynamicCache


def greedy_reference(model, kv, tokens, limit):
    n = kv[0][0].size(2) - 1
    cache = DynamicCache.from_legacy_cache(
        [(p[0][:, :, :n], p[1][:, :, :n]) for p in kv]
    )
    eos = model.generation_config.eos_token_id
    stops = set(eos if isinstance(eos, (tuple, list)) else [eos])
    token = tokens[:, :1]
    seq = []
    labels = []
    for t in range(limit):
        seq.append(token)
        pos = tokens.new_tensor([n + t])
        mask = torch.ones((1, 32, 1, n + 1 + t), device=tokens.device, dtype=torch.bool)
        out = model(
            input_ids=token,
            past_key_values=cache,
            cache_position=pos,
            position_ids=pos[None],
            attention_mask={"full_attention": mask},
            use_cache=True,
            logits_to_keep=1,
        )
        token = out.logits[0, -1].argmax().view(1, 1)
        labels.append(token.item())
        if labels[-1] in stops:
            break
    return torch.cat(seq, 1), labels


def estimate_teacher(model, kv, tokens, local_logits):
    return (
        local_logits(model, kv, tokens),
        exact_step(model, kv, tokens),
        greedy_reference(model, kv, tokens, 12),
    )


def replay_prefix(model, layers, tokens, labels, budget):
    n = layers[0][0].size(2) - 1
    cache = DynamicCache.from_legacy_cache(
        [(p[0][:, :, :n], p[1][:, :, :n]) for p in layers]
    )
    for t in range(min(len(labels), budget)):
        pos = tokens.new_tensor([n + t])
        mask = torch.ones((1, 32, 1, n + 1 + t), device=tokens.device, dtype=torch.bool)
        out = model(
            input_ids=tokens[:, t : t + 1],
            past_key_values=cache,
            cache_position=pos,
            position_ids=pos[None],
            attention_mask={"full_attention": mask},
            use_cache=True,
            logits_to_keep=1,
        )
        if out.logits[0, -1].argmax().item() != labels[t]:
            return t
    return min(len(labels), budget)


def choose_direct(model, rec, full, obs, tokens, teacher, count, ops):
    local_logits, add_delta, continuation_fit = ops
    goal, first, (seq, labels) = teacher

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

    candidates = [(score(None), None)]
    if count:
        for probe, ridge, emph in [(full, 5e-5, 0.5), (obs, 3e-4, 0.5)]:
            cand = continuation_fit(rec, probe, count, ridge, emph)
            candidates.append((score(cand), cand))
        for width, ridge, emph in [
            (full, 3e-5, 0.4),
            (full, 4e-6, 0.65),
            (full, 1e-6, 1.5),
            (obs, 1e-5, 2.2),
        ]:
            cand = feedback(design(rec, width, count, emph), count, ridge)
            candidates.append((score(cand), cand))
    candidates.sort(key=lambda item: item[0])
    # Prefer the standard solution when the answer prefix agrees. Only check
    # additional sparse residuals if it already deviates from full-cache decoding.
    best = -1
    result = None
    budget = 56
    for _, block in candidates:
        if budget <= best or best == len(labels):
            break
        layers = add_delta([(k, v.clone(), m) for k, v, m in rec], block)
        length = replay_prefix(model, layers, seq, labels, budget)
        del layers
        budget -= length + 1
        if length > best:
            result, best = block, length
    if count and best < 3 and best < len(labels):
        for ridge in [1.0e-6, 3.0e-5, 3.0e-4]:
            block = continuation_fit(rec, obs, count, ridge, 4.0)
            layers = add_delta([(k, v.clone(), m) for k, v, m in rec], block)
            length = replay_prefix(model, layers, seq, labels, len(labels))
            del layers
            if length > best:
                result, best = block, length
            if best == len(labels):
                break
    return result, best


class Identity:
    def decode(self, tokens, **kwargs):
        return list(tokens)


def realize(model, kv, ids, limit):
    n = ids.numel() - 1
    pairs = [tuple(x[:, :, :n] for x in group) for group in kv]
    return complete_batched(model, Identity(), pairs, ids, n, limit)


def compare(a, b):
    agree = 0
    for x, y in zip(a, b):
        if x != y:
            break
        agree += 1
    return {
        "equal": int(a == b),
        "prefix": agree / len(a),
        "first": int(agree > 0),
        "length": len(a),
    }


exact_step = feedback = design = None


def install(obj):
    g = obj.finalize.__globals__
    globals().update({x: g[x] for x in ("exact_step", "feedback", "design")})
    g.update(estimate_teacher=estimate_teacher, choose_direct=choose_direct)


@torch.inference_mode()
def evaluate(stage, count):
    model, tok = load()
    obj = codec(model, tok)
    install(obj)
    glob = obj.finalize.__globals__
    rows = splits.fixed_batch("dev")
    output = []
    for tag, ix, ids in items("direct", count):
        start = f.seconds()
        sample = rows[ix]
        n = ids.numel()
        row = scores_row(tag, ix, ids)
        assert tag == "prompt" and sample["length"] == n and row["weight"] >= 0.5
        obj.importance = lambda *args, row=row: row["scores"].cuda()
        torch.cuda.reset_peak_memory_stats()
        _, kv, q = f.prefill(model, ids, 32)
        t = f.seconds()
        packet = obj.compress(kv, q, {"input_ids": ids, "context_length": n})
        layers = obj.decompress(packet)
        sec = f.seconds() - t
        cap = sample["limit"]
        a = realize(model, kv, ids, min(96, cap))
        h = realize(model, layers, ids, cap)
        tokens = ids.new_tensor([[ids[0, -1].item()] + a[:-1]])
        teacher = glob["local_logits"](model, kv, tokens)
        actual = glob["local_logits"](model, layers, tokens)
        kl = float((teacher.exp() * (teacher - actual)).sum(-1).mean())
        cmp = compare(a, h[:96])
        peak = torch.cuda.max_memory_allocated() / 2**30
        output.append(
            {
                "id": sample["id"],
                "mode": tag,
                "n": n,
                "text": tok.decode(h, skip_special_tokens=True),
                "seconds": sec,
                "peak": peak,
                "cost": size(packet),
                "kl": kl,
                **cmp,
            }
        )
        print(
            stage,
            ix,
            n,
            len(a),
            round(sec, 2),
            round(f.seconds() - start, 2),
            round(peak, 2),
            cmp["equal"],
        )
        del kv, q, packet, layers, teacher, actual, row
    del obj, model, tok
    answer = f.source(rows, ("answers", "all_classes"))
    old = {
        (x["id"], x["mode"]): x
        for x in json.loads(
            (
                folder("1024984" if f.shard < 8 else "1024985") / f"real-{f.shard}.json"
            ).read_bytes()
        )
    }
    for sample, item in zip(rows, output):
        key = item["id"]
        assert sample["id"] == key
        source = answer[key]
        spec = {
            **sample,
            "answers": source["answers"],
            "classes": source["all_classes"],
        }
        ref = old[key, item["mode"]]
        assert ref["n"] == item["n"]
        item.update(
            base=ref["base"],
            score={**ref["score"], stage: float(f.score(spec, item.pop("text")))},
        )
    result(stage).write_text(json.dumps(output, allow_nan=False))


def summarize(stage, jobs):
    rows = read(stage, jobs)
    b = sum(r["base"] for r in rows)
    table = {
        "jobs": jobs,
        "n": len(rows),
        "base": b,
        "performance": {
            k: 100 * sum(r["score"][k] for r in rows) / b for k in rows[0]["score"]
        },
        "max_peak": max(r["peak"] for r in rows),
        "max_seconds": max(r["seconds"] for r in rows),
        "ratio": 147456 * sum(r["n"] for r in rows) / sum(r["cost"] for r in rows),
        **{
            k: sum(r[k] for r in rows) / len(rows)
            for k in ["seconds", "kl", "first", "prefix", "equal"]
        },
    }
    print(table)
    (HERE / "results" / (stage + ".json")).write_text(
        json.dumps(table, indent=2, allow_nan=False) + "\n"
    )


if __name__ == "__main__":
    if "," in sys.argv[2]:
        if f.shard == 0:
            summarize(*sys.argv[1:3])
    else:
        evaluate(sys.argv[1], int(sys.argv[2]))
