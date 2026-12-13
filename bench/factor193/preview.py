"""Choose among three reconstructions using only synthetic probe fidelity."""

import json
import sys
from collections import Counter

import numpy as np
import splits
import torch
from augment import readbacks
from fd import codec, f, inner, items, load, predecessor, scores_row, size
from full import apply, collect, lowrank
from probe_select import challenges, forecast, signals
from probe_select import loc as prior
from rank_dev import HERE, factor_fit, loc, use_factors
from thermal_dev import groups, rescale_k, temperatures, thermal_fit
from transfer_dev import loc as baseline


def variants(old, obj, kv, q, ids, row):
    data, wire, rec = inner(old, obj, kv, q, ids, row)
    n = ids.numel()
    probes = obj.finalize.__globals__["future_queries"](obj, kv, ids)
    extra = readbacks(obj, kv, ids)
    cov = collect(rec, kv, probes) + collect(rec, kv, extra)
    room = int(n * 147456 / 185.4) - size(wire) - 4864
    if room <= 2560:
        for name in ("equal", "refit2", "groups"):
            yield name, rec, size(wire)
        return
    block = lowrank(cov, room, 2.0)
    yield "equal", apply([(k, v.clone(), m) for k, v, m in rec], block, 1.0), None
    block = factor_fit(cov, room, 2, True)
    yield "refit2", use_factors([(k, v.clone(), m) for k, v, m in rec], block), None
    mask = groups(data)
    x, y = thermal_fit(kv, rec, mask, probes)
    u, v = thermal_fit(kv, rec, mask, extra)
    amp = dict(temperatures(x + u, y + v))["groups"]
    rescale_k(rec, mask, amp)
    cov = collect(rec, kv, probes) + collect(rec, kv, extra)
    yield "groups", apply(rec, lowrank(cov, room, 2.0), 1.0), None


def choices(metrics):
    x = metrics / metrics.mean(0).clamp_min(1.0e-6)
    criterion = x[:, :6].mean(1)
    strong = (x[:, 1:3] <= x[:1, 1:3]).all(1)
    return torch.stack(
        [criterion.argmin(), criterion.masked_fill(~strong, torch.inf).argmin()]
    )


@torch.inference_mode()
def run():
    model, tok = load()
    old = predecessor(model, tok)
    obj = codec(model, tok)
    rows = []
    for tag, i, ids in items("delay", 15):
        start = f.seconds()
        torch.cuda.reset_peak_memory_stats()
        row = scores_row(tag, i, ids)
        _, kv, q = f.prefill(model, ids, 32)
        probes = challenges(obj, ids)
        target = forecast(model, kv, probes)
        a = {}
        for name, layers, b in variants(old, obj, kv, q, ids, row):
            result = forecast(model, layers, probes)
            a[name] = signals(target, result, probes[-1])
            del layers, result
        y = torch.stack(list(a.values()))
        ix = choices(y).tolist()
        assert y.isfinite().all()
        peak = round(torch.cuda.max_memory_allocated() / 2**30, 3)
        elapsed = round(f.seconds() - start, 3)
        print(tag, i, ids.numel(), elapsed, peak, flush=True)
        rows.append(
            {
                "tag": tag,
                "ix": i,
                "n": ids.numel(),
                "elapsed": elapsed,
                "peak": peak,
                "names": list(a),
                "measure": y.tolist(),
                "index": ix,
            }
        )
        del target, kv, q, row
    loc(f.job, f.shard).write_text(json.dumps(rows, allow_nan=False))


def report(job):
    def read(f, j):
        return [r for i in range(16) for r in json.loads(f(j, i).read_bytes())]

    data = read(loc, job)
    route_names = ["full", "guarded"]
    anchors = read(prior, "1025808")
    ref = read(baseline, "1025771")
    arms = [anchors, read(loc, "1025893"), read(loc, "1025915")]
    outputs = []
    count = {k: Counter() for k in route_names}
    for r, base, *options in zip(data, ref, *arms, strict=True):
        assert all(r[k] == s[k] for s in options + [base] for k in ("tag", "n", "ix"))
        assert r["names"] == ["equal", "refit2", "groups"]
        out = {k: base[k] for k in ("tag", "n", "ix")}
        out.update(metrics={}, cost={})
        if r["tag"] == "delayed":
            assert all(base["id"] == s["id"] for s in options)
            out["id"] = base["id"]
            out["metrics"]["bf16"] = base["metrics"]["bf16"]
        for k in ("metrics", "cost"):
            out[k]["equal"] = options[0][k]["equal"]
            for name, j in zip(route_names, r["index"], strict=True):
                selected = r["names"][j]
                out[k][name] = options[j][k][selected]
                if k == "metrics":
                    count[name][selected] += 1
        outputs.append(out)
    resources = {
        "peak": max(r["peak"] for r in data),
        "max": max(r["elapsed"] for r in data),
        "mean": sum(r["elapsed"] for r in data) / len(data),
    }
    data = outputs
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
    result.update(resources=resources, routes=count)
    print(result)
    (HERE / "results" / "preview.json").write_text(
        json.dumps(result, indent=2, allow_nan=False) + "\n"
    )


if __name__ == "__main__":
    if len(sys.argv) == 1:
        run()
    else:
        report(sys.argv[1])
