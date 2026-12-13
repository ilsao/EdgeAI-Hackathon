"""Recheck the decision to keep a refinement, independent of the external answer."""

import json
import sys

import head_dev
import splits
import torch
from detail_dev import loc as prev
from fd import f, items, load, scores_row, size
from replay_dev import HERE, loc
from shared185 import OLD
from stable_head import stable_layers


def approve(model, rec, chosen, bias, pair, reference):
    tokens, _labels = pair
    trial = add_delta([(k, v.clone(), m) for k, v, m in rec], chosen)

    def check(layers):
        vals = local_logits(model, layers, tokens)
        return (reference.exp() * (reference - vals)).sum(-1)

    before = check(trial)
    head_apply(trial, bias)
    after = check(trial)
    return bool(after.mean() <= before.mean()), bool(after.max() <= before.max())


add_delta = local_logits = head_apply = None


@torch.inference_mode()
def run():
    model, tok = load()
    obj = f.codec(OLD.parent / "detail194/compress.py", 1, model, tok)
    g = obj.finalize.__globals__
    original = g["choose_direct"]
    head_dev.gradient_layers = stable_layers
    head_dev.add_delta = g["add_delta"]
    globals().update(
        add_delta=g["add_delta"],
        local_logits=g["local_logits"],
        head_apply=head_dev.head_apply,
    )
    previous = json.loads(loc("1026161", f.shard).read_bytes())
    ref = [
        r
        for r in json.loads(prev("1025978", f.shard).read_bytes())
        if r["tag"] == "prompt"
    ]
    rows = splits.fixed_batch("dev")
    records = []
    for (tag, ix, ids), item, anchor in zip(
        items("direct", 15), previous, ref, strict=True
    ):
        assert anchor["id"] == item["id"] == rows[ix]["id"]
        record = {
            "id": item["id"],
            "n": item["n"],
            "base": item["base"],
            "before": anchor["score"][2],
            "after": item["score"]["stable_head"],
            "improved": item["improved"],
            "full": False,
            "kl": False,
            "peak": False,
        }
        records.append(record)
        if not item["improved"]:
            assert record["before"] == record["after"]
            continue
        row = scores_row(tag, ix, ids)
        obj.importance = lambda *args, row=row: row["scores"].cuda()
        _, kv, q = f.prefill(model, ids, 32)
        extra = {}

        def count_reply(model, layers, tokens, labels, budget, record=record):
            length = g["replay_prefix"](model, layers, tokens, labels, budget)
            record["full"] = length == len(labels)
            return length

        def record_shift(
            model,
            rec,
            full,
            obs,
            pair,
            teacher,
            count,
            ops,
            alternate,
            record=record,
            extra=extra,
        ):
            chosen, best = original(
                model, rec, full, obs, pair, teacher, count, ops, alternate
            )
            assert alternate is None and best < len(pair[1])
            bias = head_dev.head_refine(model, rec, pair, teacher[0], chosen, best)
            assert bias is not None
            extra["offset"] = bias
            record["kl"], record["peak"] = approve(
                model, rec, chosen, bias, pair, teacher[0]
            )
            return chosen, best

        head_dev.replay_prefix = count_reply
        g["choose_direct"] = record_shift
        packet = obj.compress(kv, q, {"input_ids": ids, "context_length": ids.numel()})
        assert size((*packet, extra["offset"])) == item["cost"]
        print(ix, record["full"], record["kl"], record["peak"])
        del kv, q, packet
    loc(f.job, f.shard).write_text(json.dumps(records, allow_nan=False))


def report(job):
    rows = [r for i in range(16) for r in json.loads(loc(job, i).read_bytes())]
    assert (
        len(rows) == len({r["id"] for r in rows}) == 240
        and sum(r["improved"] for r in rows) == 47
    )
    results = {"job": job, "n": len(rows), "arms": {}}
    b = sum(r["base"] for r in rows)
    for name in ("before", "improved", "full", "kl", "peak", "full+kl", "kl+peak"):
        sel = [(name != "before" and all(r[x] for x in name.split("+"))) for r in rows]
        a = [r["after"] if use else r["before"] for r, use in zip(rows, sel)]
        results["arms"][name] = {
            "adopt": sum(sel),
            "perf": 100 * sum(a) / b,
            "rms": (sum((v - r["base"]) ** 2 for r, v in zip(rows, a)) / len(a)) ** 0.5,
        }
    print(results)
    (HERE / "results/policy.json").write_text(json.dumps(results, indent=2) + "\n")


if __name__ == "__main__":
    if len(sys.argv) == 1:
        run()
    else:
        report(sys.argv[1])
