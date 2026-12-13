"""Counterfactuals on fixed development shards. The uncompressed fields are diagnostic only."""

import json
import sys
from pathlib import Path

import numpy as np
import torch
from augment import readbacks
from fd import codec, f, inner, items, load, predecessor, scores_row, size
from full import apply, collect, lowrank
from panel176 import grade, labels
from thermal_dev import groups

HERE = Path(__file__).resolve().parent


def loc(job, sh):
    d = f.WORK / "key196" / str(job)
    d.mkdir(exist_ok=True, parents=True)
    return d / f"{sh}.json"


def restore(old, obj, kv, q, ids, row):
    data, wire, rec = inner(old, obj, kv, q, ids, row)
    room = 1474560 * ids.numel() // 1854 - size(wire) - 4864
    if room > 2560:
        probes = obj.finalize.__globals__["future_queries"](obj, kv, ids)
        cov = collect(rec, kv, probes) + collect(rec, kv, readbacks(obj, kv, ids))
        rec = apply(rec, lowrank(cov, room, 2.0), 1.0)
    return rec, groups(data)


def restore_some(kv, rec, mask, stream, sel):
    out = []
    for raw, est, u in zip(kv, rec, mask):
        v = list(est)
        v[stream] = torch.where((u == sel)[None, :, :, None], raw[stream], est[stream])
        out.append(tuple(v))
    return out


def variants(kv, rec, mask):
    yield "equal", rec
    yield "original_k", [(k, v, m) for (k, _), (_, v, m) in zip(kv, rec)]
    yield "original_v", [(k, v, m) for (_, v), (k, _, m) in zip(kv, rec)]
    for j in range(2):
        for sel, name in enumerate(["shared", "pq", "detail"]):
            yield ("k_" if j == 0 else "v_") + name, restore_some(kv, rec, mask, j, sel)


@torch.inference_mode()
def run():
    model, tok = load()
    old = predecessor(model, tok)
    obj = codec(model, tok)
    out = []
    for tag, ix, ids in items("delay", 4):
        start = f.seconds()
        _, kv, q = f.prefill(model, ids, 32)
        data = scores_row(tag, ix, ids)
        rec, mask = restore(old, obj, kv, q, ids, data)
        target = labels(model, tok, tag, ix, kv, ids)
        record = {"tag": tag, "ix": ix, "metrics": {}}
        for name, layers in variants(kv, rec, mask):
            record["metrics"][name] = grade(model, tok, tag, layers, target)
            del layers
        print(tag, ix, ids.numel(), round(f.seconds() - start, 2))
        out.append(record)
        del rec, mask, kv, q, data, target
    loc(f.job, f.shard).write_text(json.dumps(out, allow_nan=False))


def report(job):
    rows = [r for i in range(16) for r in json.loads(loc(job, i).read_bytes())]
    result = {"job": job}
    for tag in ["race", "delayed"]:
        sub = [r for r in rows if r["tag"] == tag]
        assert len(sub) == 64
        scores = {}
        for name in sub[0]["metrics"]:
            a = np.asarray([r["metrics"][name] for r in sub]).reshape(-1, 4)
            s = {
                "kl": float(a[:, 0].mean()),
                "agree": float(a[:, 1 if tag == "race" else 2].mean()),
            }
            if tag == "race":
                s["correct"] = int(a[:, 2].sum())
            else:
                s["first_kl"] = float(a[:, 1].mean())
                s["first"] = float(a[:, 3].mean())
            scores[name] = s
        result[tag] = scores
    print(result)
    (HERE / "results/ablation.json").write_text(json.dumps(result, indent=2) + "\n")


if __name__ == "__main__":
    if len(sys.argv) == 1:
        run()
    else:
        report(sys.argv[1])
