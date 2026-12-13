"""Full direct dev generation against the archived task scores."""

import json
import sys

import splits
import torch
from continuation import complete_batched
from probe_select import loc as former
from rank_dev import HERE, loc
from rescue import install


def result(stage):
    return loc(f.job, f.shard)


def read(stage, job):
    return [r for i in range(16) for r in json.loads(loc(job, i).read_bytes())]


from panel176 import items, load, size
from shared185 import OLD, f, folder
from trade185 import scores_row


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
    obj = f.codec(OLD.parent / "sentry192/compress.py", 1, model, tok)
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
            for k in ["seconds", "kl", "first", "prefix", "equal", "two"]
        },
    }
    import numpy as np

    assert len(rows) == 240
    prev = [r for i in range(16) for r in json.loads(former("1025800", i).read_bytes())]
    assert [(r["id"], r["base"]) for r in rows] == [(r["id"], r["base"]) for r in prev]
    den = np.array([r["base"] for r in rows])
    idx = (
        np.random.default_rng(176604)
        .random((20000, len(rows)), dtype=np.float32)
        .argpartition(29, axis=1)[:, :30]
    )
    for name, group in [("cascade", prev), (stage, rows)]:
        s = np.array([r["score"][name] for r in group])
        table[name] = {
            "below95": float(np.mean(s[idx].sum(1) < 0.95 * den[idx].sum(1))),
            "perf": float(100 * s.sum() / den.sum()),
            "rms": float(np.sqrt(np.mean((s - den) ** 2))),
        }
    table["changed"] = sum(
        a["score"][stage] != b["score"]["cascade"]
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
