"""Shared driver for fixed development data, with paired aggregate metrics only."""

import json
import sys
from pathlib import Path

import torch
from budget185 import alt, context
from panel176 import grade, items, labels, load, size
from shared185 import f, predecessor
from study185 import fallback_weight
from trade185 import codec, scores_row

HERE = Path(__file__).resolve().parent
ROOT = f.WORK / "pool185"


def result(stage, j=None, shard=None):
    d = ROOT / (str(j) if j else str(f.job))
    d.mkdir(exist_ok=True, parents=True)
    return d / f"{stage}-{f.shard if shard is None else shard}.json"


def read(stage, jobs):
    jobs = jobs.split(",")
    assert len(jobs) in (1, 2)
    return [
        r
        for i in range(16)
        for r in json.loads(
            result(stage, jobs[i // 8 if len(jobs) == 2 else 0], i).read_bytes()
        )
    ]


def summarize(stage, jobs):
    rows = read(stage, jobs)
    table = {"jobs": jobs, "peak": max(r["peak"] for r in rows)}
    for tag in ("race", "delayed", "prompt"):
        group = [r for r in rows if r["tag"] == tag]
        if not group:
            continue
        out = {}
        for name in group[0]["metrics"]:
            a = torch.tensor(
                [r["metrics"][name] for r in group], dtype=torch.float64
            ).reshape(-1, 4)
            d = {
                "n": len(a),
                "metrics": a.mean(0).tolist(),
                "ratio": sum(r["n"] * 147456 for r in group)
                / sum(r["size"][name] for r in group),
                "min": min(r["n"] * 147456 / r["size"][name] for r in group),
            }
            if tag == "race":
                d["correct"] = int(a[:, 2].sum())
            if name in group[0]["debug"]:
                for k in group[0]["debug"][name]:
                    d[k] = sum(r["debug"][name][k] for r in group) / len(group)
            out[name] = d
        table[tag] = out
    if "race" in table and "delayed" in table:

        def metrics(k):
            r = table["race"][k]["metrics"]
            d = table["delayed"][k]["metrics"]
            return [r[0], 1 - r[1], 1 - r[2], d[0], 1 - d[2], 1 - d[3]]

        weights = [0.1, 0.1, 0.3, 0.2, 0.15, 0.15]
        table["loss"] = {
            k: sum(
                w * x / y for w, x, y in zip(weights, metrics(k), metrics("lift185"))
            )
            for k in table["delayed"]
        }
    dst = HERE / "results" / (stage + ".json")
    dst.write_text(json.dumps(table, indent=2, allow_nan=False) + "\n")
    print(table)


def inner(old, obj, kv, q, ids, row):
    g = obj.finalize.__globals__
    data = old.inner_packet(row["packet"])
    wire = g["wire185"](obj, data)
    count = fallback_weight(ids.numel(), wire)
    if count < 3:
        old.params.update({k: obj.params[k] for k in ["center", "enc", "dec"]})
        data, _, _ = alt(
            old, kv, ids, row, context(old, kv, q, ids, row), 16, -46 * ids.numel()
        )
        wire = g["wire185"](obj, data)
        count = fallback_weight(ids.numel(), wire)
    assert count > 0
    rec = obj.recover(data)
    probe = g["future_queries"](obj, kv, ids)
    score = g["pair_options"](rec, kv, probe)["balanced"]
    return data, wire, rec, probe, score, count


def reference(obj, kv, wire, rec, score, count):
    g = obj.finalize.__globals__
    block = g["compact_pair"](rec, kv, score, count)
    out = g["compact_add"]([(k.clone(), v.clone(), m) for k, v, m in rec], block)
    return out, size((wire, block, False))


@torch.inference_mode()
def run(stage, count, variants, kind="delay"):
    model, tok = load()
    old = predecessor(model, tok)
    obj = codec(model, tok)
    rows = []
    for tag, ix, ids in items(kind, count):
        start = f.seconds()
        torch.cuda.reset_peak_memory_stats()
        row = scores_row(tag, ix, ids)
        assert (tag == "prompt") == (row["weight"] >= 0.5)
        n = ids.numel()
        _, kv, q = f.prefill(model, ids, 32)
        results = {"fit176": row["fit176"]}
        costs = {"fit176": size(row["packet"])}
        debug = {}
        gold = labels(model, tok, tag, ix, kv, ids)
        for name, layers, b, meta in variants(old, obj, kv, q, ids, row):
            assert b * 1851 <= n * 1474560, (name, n, b)
            results[name] = grade(model, tok, tag, layers, gold)
            costs[name] = b
            debug[name] = meta
            del layers
        peak = round(torch.cuda.max_memory_allocated() / 2**30, 2)
        print(tag, ix, n, stage, round(f.seconds() - start, 2), peak, flush=True)
        rows.append(
            {
                "n": n,
                "tag": tag,
                "ix": ix,
                "metrics": results,
                "size": costs,
                "debug": debug,
                "peak": peak,
            }
        )
        del gold, kv, q, row
    result(stage).write_text(json.dumps(rows, allow_nan=False))


if __name__ == "__main__" and not f.shard:
    summarize(*sys.argv[1:3])
