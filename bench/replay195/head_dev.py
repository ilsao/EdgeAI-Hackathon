"""Full direct dev generation against the archived task scores."""

import json
import sys

import splits
import torch
from continuation import complete_batched
from detail_dev import loc as old_detail
from gradient_dev import gradient_layers, projection
from rank_dev import loc as former
from replay_dev import HERE, loc


def result(stage):
    return loc(f.job, f.shard)


def read(stage, job):
    return [r for i in range(16) for r in json.loads(loc(job, i).read_bytes())]


from panel176 import items, load, size
from shared185 import OLD, f, folder
from trade185 import scores_row

add_delta = replay_prefix = None


def head_pack(std, step):
    energy = step.square().sum(-1).flatten()
    rows = energy.topk(64, sorted=False).indices.sort().values
    values = (std * step).flatten(0, 1)[rows].view(-1, 4, 32)
    s = (values.abs().amax(-1, True).clamp_min(1.0e-8) / 7.0).clamp_min(1.0e-7).half()
    a = ((values / s).round().clamp(-7, 7) + 7).byte()
    return rows.short().cpu(), (a[..., ::2] + 16 * a[..., 1::2]).cpu(), s.cpu()


def head_dense(block):
    rows, codes, s = block
    a = codes.cuda()
    q = torch.stack((a % 16, a // 16), -1).flatten(-2)
    v = ((q.float() - 7) * s.cuda()).flatten(1)
    dense = torch.zeros(288, 128, device=a.device)
    dense[rows.cuda().long()] = v
    return dense.view(36, 8, 128)


def head_apply(layers, block):
    dense = head_dense(block)
    for i, (_, v, _) in enumerate(layers):
        v[0, :, 4:-5] = (v[0, :, 4:-5].float() + dense[i, :, None]).bfloat16()
    return layers


def head_refine(model, rec, pair, reference, chosen, best):
    tokens, labels = pair
    if best < 0 or best >= tokens.size(1) or torch.is_inference(model.lm_head.weight):
        return None
    trial = add_delta([(k, v.clone(), m) for k, v, m in rec], chosen)
    cache = [(k[:, :, :-1], v[:, :, :-1]) for k, v, _ in trial]
    n = cache[0][0].size(2)
    t = torch.arange(tokens.size(1), device=tokens.device)
    mask = torch.nn.functional.pad(t[None, :] <= t[:, None], (n, 0), value=True)
    qs = (tokens, t[None] + n, mask[None, None], t, t + n)
    std = torch.stack([projection(v)[1][:, 0] for _, v in cache])
    step = torch.zeros(36, 8, 128, device=t.device)
    bias = None
    for _ in range(3):

        def loss(y):
            # Match the teacher distribution while preserving low-margin greedy decisions.
            goal = reference.clone()
            target = labels.clone()
            other = y.scatter(1, target[:, None], -torch.inf).amax(1)
            missed = (other - y.gather(1, target[:, None])[:, 0] + 0.25).clamp_min(0)
            kl = (goal.exp() * (goal - y)).sum(1)
            return missed.square().sum() + 0.2 * kl.sum()

        g, score = gradient_layers(model, cache, qs, std, step, loss)
        scale = g.square().mean(-1, True).sqrt()
        u = g / (scale + scale.mean()).clamp_min(1.0e-9)
        length = (score / (g * u).sum().clamp_min(1.0e-9)).clamp(0, 0.012)
        step = (step - 1.25 * length * u).nan_to_num().clamp(-0.06, 0.06)
        bias = head_pack(std, step)
        step = head_dense(bias) / std
    del cache
    live = head_apply(trial, bias)
    length = replay_prefix(model, live, tokens, labels.tolist(), len(labels))
    if length > best:
        return bias
    return None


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


@torch.inference_mode()
def evaluate(stage, count):
    model, tok = load()
    obj = f.codec(OLD.parent / "detail194/compress.py", 1, model, tok)
    glob = obj.finalize.__globals__
    globals().update({k: glob[k] for k in ("add_delta", "replay_prefix")})
    original = glob["choose_direct"]
    signal = {}

    def compete(model, rec, full, obs, pair, teacher, count, ops, alternate):
        chosen, best = original(
            model, rec, full, obs, pair, teacher, count, ops, alternate
        )
        if alternate is None and 0 <= best < len(pair[1]):
            shift = head_refine(model, rec, pair, teacher[0], chosen, best)
            signal["improved"] = shift
        return chosen, best

    glob["choose_direct"] = compete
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
        signal.clear()
        packet = obj.compress(kv, q, {"input_ids": ids, "context_length": n})
        layers = obj.decompress(packet)
        if signal.get("improved") is not None:
            head_apply(layers, signal["improved"])
            packet = (*packet, signal["improved"])
        assert size(packet) * 1851 <= 1474560 * n
        sec = f.seconds() - t
        assert not f.hooks(model)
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
                "tested": int(bool(signal)),
                "improved": int(signal.get("improved") is not None),
                "mode": tag,
                "n": n,
                "text": tok.decode(h, skip_special_tokens=True),
                "seconds": sec,
                "peak": peak,
                "cost": size(packet),
                "two": int(packet[1] is not None and len(packet[1]) == 2),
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
            for k in [
                "seconds",
                "kl",
                "first",
                "prefix",
                "equal",
                "two",
                "tested",
                "improved",
            ]
        },
    }
    import numpy as np

    assert len(rows) == 240
    prev = [r for i in range(16) for r in json.loads(former("1025896", i).read_bytes())]
    assert [(r["id"], r["base"]) for r in rows] == [(r["id"], r["base"]) for r in prev]
    prior = [
        r
        for i in range(16)
        for r in json.loads(old_detail("1025978", i).read_bytes())
        if r["tag"] == "prompt"
    ]
    assert [(r["id"], r["n"]) for r in rows] == [(r["id"], r["n"]) for r in prior]
    for r, old in zip(rows, prior, strict=True):
        r["score"]["detail194"] = old["score"][2]
    table["diff_detail"] = sum(
        r["score"]["detail194"] != r["score"][stage] for r in rows
    )
    table["drift"] = sum(
        not r["improved"] and r["score"]["detail194"] != r["score"][stage] for r in rows
    )
    den = np.array([r["base"] for r in rows])
    idx = (
        np.random.default_rng(176604)
        .random((20000, len(rows)), dtype=np.float32)
        .argpartition(29, axis=1)[:, :30]
    )
    for name, group in [("rescue", prev), ("detail194", rows), (stage, rows)]:
        s = np.array([r["score"][name] for r in group])
        table[name] = {
            "below95": float(np.mean(s[idx].sum(1) < 0.95 * den[idx].sum(1))),
            "perf": float(100 * s.sum() / den.sum()),
            "rms": float(np.sqrt(np.mean((s - den) ** 2))),
        }
    table["changed"] = sum(
        a["score"][stage] != b["score"]["rescue"]
        for a, b in zip(rows, prev, strict=True)
    )
    print(table)
    (HERE / "results" / (stage + ".json")).write_text(
        json.dumps(table, indent=2, allow_nan=False) + "\n"
    )


if __name__ == "__main__":
    if len(sys.argv[2]) >= 6:
        if f.shard == 0:
            summarize(*sys.argv[1:3])
    else:
        evaluate(sys.argv[1], int(sys.argv[2]))
