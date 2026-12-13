"""Calibrate low-margin candidate selection using context views on the fixed direct panel."""

import json
import sys

import splits
import torch
from contrast_dev import examples
from direct193 import realize
from fd import f, load, scores_row, size
from gain_dev import loc as stop_loc
from knn_dev import HERE, loc
from mc import DATA
from shared185 import OLD
from transformers import DynamicCache


def evaluate(model, kv, queries, ids, idx, gap, prior):
    n = ids.numel()
    width = min(n - 4, 256)
    b = n - width
    num = (b + 127) // 128
    pos = torch.arange(n, device=ids.device)
    blocks = pos[:b] // 128
    mass = kv[0][0].new_zeros(num, dtype=torch.float32)
    for (k, _), query in zip(kv, queries):
        x = query[0].reshape(8, -1, 128)
        z = (x @ k[0].transpose(1, 2)).float() / 128**0.5
        weights = z.softmax(-1)[:, :, :b].mean((0, 1))
        weights[:4] = 0
        reduce = (
            torch.nn.functional.pad(weights, (0, num * 128 - b)).view(num, 128).sum(-1)
        )
        mass += reduce / reduce.sum().clamp_min(1.0e-5).sqrt()
    # Keep neighbors of locally informative spans as well.
    smooth = (
        mass
        + 0.25 * torch.nn.functional.pad(mass, (1, 0))[:-1]
        + 0.25 * torch.nn.functional.pad(mass, (0, 1))[1:]
    )
    rank = (-smooth).argsort(stable=True).argsort()

    def view(keep, repeat=0):
        start = n - (width if repeat == 0 else repeat)
        take = pos[:b][keep] if repeat == 0 else pos
        tail = pos[start:] + (repeat if repeat else 0)
        mask = torch.nn.functional.pad(
            tail[None, :] <= tail[:, None], (len(take), 0), value=True
        )
        prefix = [(k.index_select(2, take), v.index_select(2, take)) for k, v in kv]
        out = model(
            input_ids=ids[:, start:],
            attention_mask={"full_attention": mask[None, None]},
            position_ids=tail[None],
            cache_position=tail,
            past_key_values=DynamicCache.from_legacy_cache(prefix),
            use_cache=True,
            logits_to_keep=1,
        )
        z = out.logits[0, 0, idx].float()
        return (z[0] - z[1]).clamp(-4.0, 4.0)

    keep = rank[blocks] < max(1, num // 3)
    high = view(keep | (pos[:b] < 4))
    low = view(~keep | (pos[:b] < 4))
    repeat = (view(None, 128) + view(None, 256)) * 0.5
    return {
        "prior": prior,
        "retrieve": prior + 0.50 * (high - gap),
        "difference": prior + 0.25 * (high - low),
        "paired": 0.5 * (gap + high) - 0.25 * low,
        "reread": prior + 0.5 * (repeat - gap),
        "vote": prior + ((high - gap) + (repeat - gap)) * 0.25,
    }


def estimates(g, model, kv, queries, ids, first):
    top, idx = first.topk(2)
    gap = top[0] - top[1]
    stop = torch.stack([g["stop_prob"](model, kv, ids, z) for z in idx])
    if float(stop.min()) > 0.5:
        prior = gap - 0.25 * g["view_gaps"](model, kv, ids, idx).mean()
    else:
        prior = g["longer_gap"](model, kv, ids, first)
    return evaluate(model, kv, queries, ids, idx, gap, prior)


@torch.inference_mode()
def run():
    model, tok = load()
    obj = f.codec(OLD.parent / "key196/compress.py", 1, model, tok)
    g = obj.finalize.__globals__
    old = g["contrast"]
    rows = splits.fixed_batch("dev")
    output = []
    for tag, ix, j, ids, limit in examples(rows):
        n = ids.numel()
        _, kv, q = f.prefill(model, ids, 32)
        first = g["exact_step"](model, kv, ids[:, -1:])
        top, _idx = first.topk(2)
        rec = {"tag": tag, "ix": ix, "j": j, "n": n, "choices": {}}
        if float(top[0] - top[1]) <= 1.5:
            scores = estimates(g, model, kv, q, ids, first)
            choices = {k: bool(z < 0) for k, z in scores.items()}
            assert choices["prior"] == (old(model, kv, ids, first) is not None)
            rec["choices"] = choices
            if len(set(choices.values())) > 1:
                if tag == "prompt":
                    row = scores_row(tag, ix, ids)
                    obj.importance = lambda *args, row=row: row["scores"].cuda()
                answers = []
                costs = []
                for yes in [False, True]:

                    def alternate(model, kv, ids, first, yes=yes):
                        return int(first.topk(2).indices[1]) if yes else None

                    g["contrast"] = alternate
                    packet = obj.compress(
                        kv, q, {"input_ids": ids, "context_length": n}
                    )
                    layers = obj.decompress(packet)
                    assert size(packet) * 1851 <= n * 1474560
                    costs.append(size(packet))
                    y = realize(model, layers, ids, limit)
                    answers.append(tok.decode(y, skip_special_tokens=True))
                    del layers, packet
                rec.update(answers=answers, cost=costs)
                g["contrast"] = old
                print(tag, len(output), n, flush=True)
        del kv, q
        assert not f.hooks(model)
        output.append(rec)
    del obj, model, tok, g
    ref = f.source(rows, ("answers", "all_classes"))
    saved = json.loads(stop_loc("1026382", f.shard).read_bytes())
    for r, prev in zip(output, saved, strict=True):
        i = r["ix"]
        assert all(r[k] == prev[k] for k in ("tag", "ix", "j", "n"))
        base = prev["base"]
        prior = prev["score"][int(prev["choices"].get("balance", False))]
        assert r["choices"].get("prior") == prev["choices"].get("balance")
        r["prior"] = prior
        r["base"] = base
        if "answers" not in r:
            r["score"] = [prior, prior]
            continue
        answers = r.pop("answers")
        if r["tag"] == "race":
            target = torch.load(DATA / f"dev{i}.pt", weights_only=True)[r["j"]][1]
            r["score"] = [int(a.strip().upper() == target) for a in answers]
        else:
            sample = rows[i]
            src = ref[sample["id"]]
            spec = {**sample, "answers": src["answers"], "classes": src["all_classes"]}
            r["score"] = [float(f.score(spec, a)) for a in answers]
    loc(f.job, f.shard).write_text(json.dumps(output, allow_nan=False))


def report(job):
    rows = [
        dict(r, shard=i)
        for i in range(16)
        for r in json.loads(loc(job, i).read_bytes())
    ]
    report = {"job": job}
    for tag, count in [("race", 1200), ("prompt", 240)]:
        data = [r for r in rows if r["tag"] == tag]
        assert (
            len(data)
            == len(
                {
                    ((r["shard"] if tag == "prompt" else 0), r["ix"], r["j"])
                    for r in data
                }
            )
            == count
        )
        base = sum(r["base"] for r in data)

        def get(r, name):
            return r["score"][int(r["choices"].get(name, False))]

        res = {}
        for name in next(r["choices"] for r in data if r["choices"]):
            changes = [get(r, name) - get(r, "prior") for r in data]
            res[name] = {
                "total": sum(get(r, name) for r in data),
                "perf": 100 * sum(get(r, name) for r in data) / base,
                "affected": sum(
                    r["choices"].get(name) != r["choices"].get("prior") for r in data
                ),
                "improved": sum(x > 0 for x in changes),
                "worse": sum(x < 0 for x in changes),
                "delta": sum(changes),
            }
        report[tag] = {
            "base": base,
            "n": len(data),
            "arms": res,
            "drift": sum(get(r, "prior") != r["prior"] for r in data),
        }
    print(report)
    (HERE / "results/retrieval.json").write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    if len(sys.argv) == 1:
        run()
    else:
        report(sys.argv[1])
