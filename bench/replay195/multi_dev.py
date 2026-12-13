"""Full dev decoding of all cases affected by averaging four context lengths."""

import json
import sys

import splits
import torch
from contrast_dev import examples
from detail_dev import loc as old_loc
from direct193 import realize
from fd import f, load, scores_row, size
from mc import DATA
from replay_dev import HERE, loc
from shared185 import OLD
from views_dev import view_gaps


def multi_contrast(model, kv, ids, first):
    top, idx = first.topk(2)
    gap = top[0] - top[1]
    if float(gap) > 1.5:
        return None
    if gap < 0.25 * view_gaps(model, kv, ids, idx).mean():
        return int(idx[1])
    return None


@torch.inference_mode()
def run():
    model, tok = load()
    obj = f.codec(OLD.parent / "detail194/compress.py", 1, model, tok)
    g = obj.finalize.__globals__
    # Compare to 1025978 in its own lossless wrapper, also measuring byte drift.
    sentry = f.codec(OLD.parent / "sentry192/compress.py", 1, None, None)
    g["compact_wire"] = lambda obj, wire, payload: sentry.finalize.__globals__[
        "compact_wire"
    ](wire, payload)
    old = g["contrast"]
    rows = splits.fixed_batch("dev")
    output = []
    for tag, ix, j, ids, limit in examples(rows):
        n = ids.numel()
        _, kv, q = f.prefill(model, ids, 32)
        first = g["exact_step"](model, kv, ids[:, -1:])
        a = old(model, kv, ids, first)
        b = multi_contrast(model, kv, ids, first)
        rec = {
            "tag": tag,
            "ix": ix,
            "j": j,
            "n": n,
            "changed": a != b,
            "used_before": a is not None,
            "used_after": b is not None,
        }
        if a != b:
            if tag == "prompt":
                row = scores_row(tag, ix, ids)
                obj.importance = lambda *args, row=row: row["scores"].cuda()
            answers = []
            costs = []
            for fn in [old, multi_contrast]:
                g["contrast"] = fn
                packet = obj.compress(kv, q, {"input_ids": ids, "context_length": n})
                layers = obj.decompress(packet)
                assert size(packet) * 1851 <= n * 1474560
                costs.append(size(packet))
                y = realize(model, layers, ids, limit)
                answers.append(tok.decode(y, skip_special_tokens=True))
                del layers, packet
            rec.update(answers=answers, cost=costs)
        del kv, q
        assert not f.hooks(model)
        output.append(rec)
    del obj, model, tok, g
    ref = f.source(rows, ("answers", "all_classes"))
    saved = json.loads(old_loc("1025978", f.shard).read_bytes())
    for r, prev in zip(output, saved, strict=True):
        i = r["ix"]
        assert all(r[k] == prev[k] for k in ("tag", "ix", "j", "n"))
        base, _, prior = prev["score"]
        r["prior"] = prior
        r["oldbytes"] = prev["cost"][-1]
        if not r["changed"]:
            r["score"] = [base, prior, prior]
            r["cost"] = [r["oldbytes"]] * 2
            continue
        answers = r.pop("answers")
        if r["tag"] == "race":
            target = torch.load(DATA / f"dev{i}.pt", weights_only=True)[r["j"]][1]
            r["score"] = [base] + [int(a.strip().upper() == target) for a in answers]
        else:
            sample = rows[i]
            assert sample["id"] == prev["id"]
            src = ref[sample["id"]]
            spec = {**sample, "answers": src["answers"], "classes": src["all_classes"]}
            r["score"] = [base] + [float(f.score(spec, a)) for a in answers]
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
        scores = [sum(r["score"][j] for r in data) for j in range(3)]
        report[tag] = {
            "n": len(data),
            "scores": scores,
            "performance": [100 * s / scores[0] for s in scores[1:]],
            "changed": sum(r["changed"] for r in data),
            "better": sum(r["score"][2] > r["score"][1] for r in data),
            "worse": sum(r["score"][2] < r["score"][1] for r in data),
            "drift": sum(r["score"][1] != r["prior"] for r in data),
            "byte_drift": sum(r["oldbytes"] != r["cost"][0] for r in data),
            "ratio": [
                147456 * sum(r["n"] for r in data) / sum(r["cost"][j] for r in data)
                for j in [0, 1]
            ],
        }
    print(report)
    (
        HERE
        / ("results/multi-detail.json" if job == "1026084" else "results/multi.json")
    ).write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    if len(sys.argv) == 1:
        run()
    else:
        report(sys.argv[1])
