"""Evaluate attention readout error under the output projection metric."""

import json
import sys
from pathlib import Path

import numpy as np
import splits
import torch
from augment import readbacks
from fd import codec, f, inner, items, load, predecessor, scores_row, size
from full import apply, collect, mode, normal, quantize
from panel176 import grade, labels
from probe_select import loc as prior
from real185 import score_group
from transfer_dev import loc as baseline
from transfer_dev import text_scores

HERE = Path(__file__).resolve().parent


def loc(job, i):
    d = f.WORK / "replay195" / str(job)
    d.mkdir(exist_ok=True, parents=True)
    return d / f"{i}.json"


def output_metric(model):
    grams = []
    for layer in model.model.layers:
        w = layer.self_attn.o_proj.weight.reshape(-1, 32, 128).transpose(0, 1).float()
        grams.append((w.transpose(1, 2) @ w).reshape(8, 4, 128, 128).mean(1))
        del w
    return torch.cat(grams)


def metric_rank(cov, free, reg, gram, level, pool):
    scale = gram.diagonal(dim1=1, dim2=2).mean(1)
    if pool:
        scale = scale.view(36, 8).mean(1, True).expand(-1, 8).reshape(-1)
    normalized = gram / scale[:, None, None].clamp_min(1.0e-8)
    metric = level * normalized + (1 - level) * torch.eye(128, device=gram.device)
    root = torch.linalg.cholesky_ex(metric)[0]
    sol, c = normal(cov, reg)
    sol = sol @ root
    c = (root.transpose(1, 2) @ c) @ root
    m = min(8, max(2, free // (288 * 68)))
    ls = []
    gains = []
    for _ in range(m):
        x, g, c = mode(sol, c)
        ls.append(x)
        gains.append(g)
    weight = torch.stack(gains, 1)
    energy = (metric * cov[:, 129:, 129:]).sum((1, 2)).unsqueeze(1)
    scores = weight / (1 + energy).sqrt()
    take = min(max(0, (free - 2304) // 136), scores.numel())
    idx = scores.flatten().topk(take, sorted=False).indices.sort().values
    full = torch.stack(ls, 1)
    # If Y' = Y L, the right factor in the original coordinates is L^{-T} u.
    right = torch.linalg.solve_triangular(
        root.transpose(1, 2), full[:, :, 129:].transpose(1, 2), upper=True
    )
    factors = torch.cat([full[:, :, :129], right.transpose(1, 2)], -1).flatten(0, 1)[
        idx
    ]
    vec = torch.stack([factors[:, 1:129], factors[:, 129:]], 1)
    return (
        (idx // m).short().cpu(),
        factors[:, :1].contiguous().half().cpu(),
        quantize(vec),
    )


def variants(old, obj, kv, q, ids, row):
    _, wire, rec = inner(old, obj, kv, q, ids, row)
    n = ids.numel()
    g = obj.finalize.__globals__
    room = 1474560 * n // 1854 - size(wire) - 4864
    cov = collect(rec, kv, g["future_queries"](obj, kv, ids)) + collect(
        rec, kv, readbacks(obj, kv, ids)
    )
    gram = output_metric(obj.model)
    for name, level, pool in [
        ("output", 0.995, False),
        ("blend", 0.5, False),
        ("pooled", 0.995, True),
    ]:
        if room <= 2560:
            yield name, rec, size(wire)
            continue
        block = metric_rank(cov, room, 2.0, gram, level, pool)
        live = apply([(k, v.clone(), m) for k, v, m in rec], block, 1.0)
        yield name, live, size((wire[0], block, False))
        del live


@torch.inference_mode()
def test(count):
    model, tok = load()
    obj = codec(model, tok)
    old = predecessor(model, tok)
    rows = splits.fixed_batch("dev")
    output = []
    for tag, ix, ids in items("delay", count):
        n = ids.numel()
        row = scores_row(tag, ix, ids)
        assert row["weight"] < 0.5
        start = f.seconds()
        _, kv, q = f.prefill(model, ids, 32)
        if tag == "race":
            gold = labels(model, tok, tag, ix, kv, ids)
        else:
            assert rows[ix]["cut"] == n
            s, limit = torch.load(f.tmp / f"suffix{ix}", weights_only=True)
        record = {"tag": tag, "ix": ix, "n": n, "cost": {}, "metrics": {}}
        for name, layers, cost in variants(old, obj, kv, q, ids, row):
            assert cost * 1851 <= n * 1474560
            record["cost"][name] = cost
            if tag == "race":
                record["metrics"][name] = grade(model, tok, tag, layers, gold)
            else:
                record["metrics"][name] = score_group(
                    model, tok, tag, ids, s, limit, layers
                )
            del layers
        if tag == "race":
            del gold
        assert not f.hooks(model)
        print(tag, ix, n, round(f.seconds() - start, 2), flush=True)
        output.append(record)
        del kv, q, row
    del obj, old, model, tok
    # No answer fields are available to any of the codecs.
    refs = f.source(rows, ("answers", "all_classes"))
    for r in output:
        if r["tag"] == "race":
            continue
        sample = rows[r["ix"]]
        entry = refs[sample["id"]]
        spec = {**sample, "answers": entry["answers"], "classes": entry["all_classes"]}
        r["metrics"] = {
            k: text_scores(spec, entry["answers"], answer)
            for k, answer in r["metrics"].items()
        }
        r["id"] = sample["id"]
    loc(f.job, f.shard).write_text(json.dumps(output, allow_nan=False))


def report(job):
    data = [r for i in range(16) for r in json.loads(loc(job, i).read_bytes())]
    ref = [
        r for i in range(16) for r in json.loads(baseline("1025771", i).read_bytes())
    ]
    anchors = [
        r for i in range(16) for r in json.loads(prior("1025808", i).read_bytes())
    ]
    for r, y, z in zip(data, ref, anchors, strict=True):
        fields = ("tag", "ix", "n") + (("id",) if r["tag"] == "delayed" else ())
        assert all(r[k] == y[k] == z[k] for k in fields)
        for key in ["metrics", "cost"]:
            r[key]["equal"] = z[key]["equal"]
        r["cost"]["wide"] = y["cost"]["wide"]
        r["metrics"]["wide"] = y["metrics"]["wide"]
        if r["tag"] == "delayed":
            r["metrics"]["bf16"] = y["metrics"]["bf16"]
    race = [r for r in data if r["tag"] == "race"]
    lb = [r for r in data if r["tag"] == "delayed"]
    assert len(lb) == len(race) == len({r["id"] for r in lb}) == 240
    assert {r["id"] for r in lb} == {r["id"] for r in splits.manifest("dev")}
    rng = np.random.default_rng(176604)
    index = rng.random((20000, len(lb)), dtype=np.float32).argpartition(29, axis=1)[
        :, :30
    ]
    base = np.array([r["metrics"]["bf16"] for r in lb])
    den = base[index].sum(1)
    result = {"job": job, "n": len(lb), "den": base.sum(0).tolist(), "arms": {}}
    for name in race[0]["metrics"]:
        a = np.array([r["metrics"][name] for r in race]).reshape(-1, 4)
        s = np.array([r["metrics"][name] for r in lb])
        rate = 100 * s[index].sum(1) / np.where(den == 0, 1, den)
        tab = {
            "correct": int(a[:, 2].sum()),
            "agreement": float(a[:, 1].mean()),
            "out": int(a[:, 3].sum()),
            "kl": float(a[:, 0].mean()),
            "perf": (100 * s.sum(0) / base.sum(0)).tolist(),
            "score": s.sum(0).tolist(),
            "below95": (((rate < 95) & (den > 0)).sum(0) / (den > 0).sum(0)).tolist(),
            "ratio": sum(x["n"] * 147456 for x in lb)
            / sum(x["cost"][name] for x in lb),
        }
        tab["risk"] = float(np.dot(tab["below95"], [0.25, 0.50, 0.25]))
        tab["cost"] = tab["risk"] + 0.4 * (1 - tab["correct"] / 1200)
        result["arms"][name] = tab
    print(result)
    (HERE / "results" / "metric.json").write_text(
        json.dumps(result, indent=2, allow_nan=False) + "\n"
    )


if __name__ == "__main__":
    if len(sys.argv) == 1:
        test(15)
    else:
        report(sys.argv[1])
