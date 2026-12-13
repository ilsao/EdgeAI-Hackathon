"""Fixed RACE train dev, first-token screen of low-confidence full-prompt views."""

import json
import sys

import torch
from detail_dev import f, load
from mc import DATA
from replay_dev import HERE, loc
from shared185 import OLD
from transformers import DynamicCache

exact_step = design = feedback = sweep = cascades = replay_prefix = save = None


def view_gaps(model, kv, ids, idx):
    n = ids.numel()
    prior = []
    for size in (128, 256, 512, 1024):
        width = min(n - 4, size)
        pos = torch.arange(n - width, n, device=ids.device)
        causal = torch.nn.functional.pad(
            pos[None, :] <= pos[:, None], (4, 0), value=True
        )
        past = [(k[:, :, :4].contiguous(), v[:, :, :4].contiguous()) for k, v in kv]
        out = model(
            input_ids=ids[:, -width:],
            attention_mask={"full_attention": causal[None, None]},
            position_ids=pos[None],
            cache_position=pos,
            past_key_values=DynamicCache.from_legacy_cache(past),
            use_cache=True,
            logits_to_keep=1,
        )
        z = out.logits[0, 0, idx].float()
        prior.append(z[0] - z[1])
        del out
    return torch.stack(prior).clamp(-4.0, 4.0)


def evidence(model, kv, ids, teacher, candidates):
    top, idx = teacher.topk(2)
    gap = top[0] - top[1]
    prior = view_gaps(model, kv, ids, idx)
    mean = prior.mean()
    return {
        "context": gap - 0.25 * prior[1],
        "multi": gap - 0.25 * mean,
        "local": gap - 0.25 * prior[:2].mean(),
        "stable": gap - 0.25 * (mean - 0.5 * prior.std(correction=0)),
        "trim": gap - 0.25 * prior.sort().values[1:-1].mean(),
        "relative": gap - 0.25 * (prior[:2].mean() - prior[2:].mean()),
    }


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
        ranked.append((float(rank), block, first_y))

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
    for _loss, block, _ in ranked:
        if budget <= best or best == len(labels):
            break
        layers = add_delta([(k, v.clone(), m) for k, v, m in rec], block)
        length = replay_prefix(model, layers, tokens, labels, budget)
        del layers
        budget -= length + 1
        if length > best:
            result, best = block, length
    save(ranked, result, best, first)
    return result, best


@torch.inference_mode()
def run():
    model, tok = load()
    obj = f.codec(OLD.parent / "sentry192/compress.py", 1, model, tok)
    g = obj.finalize.__globals__
    globals().update(
        {
            k: g[k]
            for k in (
                "exact_step",
                "design",
                "feedback",
                "sweep",
                "cascades",
                "replay_prefix",
            )
        }
    )
    g["choose_direct"] = choose_direct
    outputs = []
    for i in range(f.shard, 240, 16):
        prefix = torch.load(DATA / f"prefix{i}.pt", weights_only=True)
        start = f.seconds()
        for j, (suffix, _) in enumerate(
            torch.load(DATA / f"dev{i}.pt", weights_only=True)
        ):
            ids = torch.cat([prefix, torch.tensor(suffix)])[None].cuda()
            _, kv, q = f.prefill(model, ids, 32)
            first = exact_step(model, kv, ids[:, -1:])
            top, idx = first.topk(2)
            margin = float(top[0] - top[1])
            row = {
                "ix": i,
                "q": j,
                "n": ids.numel(),
                "gap": margin,
                "second": False,
                "selected": {},
            }

            def capture(
                ranked,
                result,
                best,
                ref,
                *,
                idx=idx,
                row=row,
                kv=kv,
                ids=ids,
                model=model,
            ):
                original = torch.stack([x[2] for x in ranked])
                sw = original.argmax(1) == idx[1]
                row["second"] = bool(sw.any())
                if not row["second"]:
                    return
                row["full"] = best
                choice = evidence(model, kv, ids, ref, original)
                row["selected"] = {k: bool(v < 0) for k, v in choice.items()}

            globals()["save"] = capture
            if margin <= 1.5:
                packet = obj.compress(
                    kv, q, {"input_ids": ids, "context_length": ids.numel()}
                )
                del packet
            globals()["save"] = None
            del capture, kv, q
            outputs.append((row, idx.tolist()))
        print(i, round(f.seconds() - start, 2), sum(r["second"] for r, _ in outputs))
    del model, obj
    results = []
    for row, options in outputs:
        target = torch.load(DATA / f"dev{row['ix']}.pt", weights_only=True)[row["q"]][1]
        words = [
            tok.decode([i], skip_special_tokens=True).strip().upper() for i in options
        ]
        row["teacher"] = int(words[0] == target)
        row["alternative"] = int(words[1] == target)
        row["valid"] = int(words[0] in ("A", "B", "C", "D"))
        results.append(row)
    loc(f.job, f.shard).write_text(json.dumps(results, allow_nan=False))


def report(job):
    rows = [r for i in range(16) for r in json.loads(loc(job, i).read_text())]
    assert len({(r["ix"], r["q"]) for r in rows}) == len(rows) == 1200
    out = {
        "job": job,
        "n": len(rows),
        "low": sum(r["gap"] <= 1.5 for r in rows),
        "possible": sum(r["second"] for r in rows),
        "bf16": sum(r["teacher"] for r in rows),
        "valid": sum(r["valid"] for r in rows),
        "policies": {},
    }
    for k in next(r["selected"] for r in rows if r["second"]):
        sub = [r for r in rows if r["selected"].get(k, False)]
        delta = [r["alternative"] - r["teacher"] for r in sub]
        out["policies"][k] = {
            "changed": len(sub),
            "improved": delta.count(1),
            "worse": delta.count(-1),
            "first": out["bf16"] + sum(delta),
        }
    print(out)
    (HERE / "results/views.json").write_text(json.dumps(out, indent=2) + "\n")


if __name__ == "__main__":
    if len(sys.argv) == 1:
        run()
    else:
        report(sys.argv[1])
