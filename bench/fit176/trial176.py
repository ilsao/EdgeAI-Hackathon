"""Paired comparison of post-coding corrections on development data only."""

import sys

import causal
import torch
from broad176 import broad_basis, fit_broad
from pair176 import pair_apply, pair_delta, pair_scores
from panel176 import (
    control,
    f,
    finish,
    grade,
    items,
    labels,
    load,
    read,
    size,
    summarize,
)
from probes import queries
from solve176 import continuation_fit
from wire176 import add_delta, capacity, pack_wire, unpack_wire


def equal(a, b):
    if isinstance(a, torch.Tensor):
        return torch.equal(a, b)
    if isinstance(a, (tuple, list)):
        return len(a) == len(b) and all(equal(x, y) for x, y in zip(a, b))
    return a == b


def linked(obj):
    finalize = obj.finalize

    def capture(kv, core, obs, w):
        obj.record = (obs, w)
        return finalize(kv, core, obs, w)

    obj.finalize = capture


def variants(obj, kv, ids, packet, wire, count, mode):
    rec = obj.decompress(packet)
    yield "project175", rec, size(packet)
    obs, _w = obj.record
    if mode == "direct":
        old = obj.steps
        obj.steps = 32
        _, extended, _ = causal.measure(obj, kv, ids)
        obj.steps = old
        for label, measure, ridge, exponent in [
            ("loose", obs, 0.0003, 0.5),
            ("tight", obs, 1.0e-5, 1.0),
            ("flat", obs, 0.00002, 0.0),
            ("decay", obs, 0.00004, 2.0),
            ("extend", extended, 0.00005, 0.5),
            ("long", extended, 0.00001, 1.5),
        ]:
            block = (
                continuation_fit(rec, measure, count, ridge, exponent)
                if count
                else None
            )
            trial = [(k, v.clone(), m) for k, v, m in rec]
            yield label, add_delta(trial, block), size((wire, block))
            del trial
        return
    if mode == "broad":
        state = broad_basis(rec, kv, queries(obj, kv, ids), count)
        for label, ridge, strength, prior in [
            ("weak", 0.4, 0.55, 0.0),
            ("low", 0.04, 0.5, 0.0),
            ("loose", 0.008, 0.4, 0.0),
            ("fresh", 0.08, 1.0, 0.0),
            ("raw", 0.2, 0.8, 1.0),
            ("near", 0.015, 0.65, 0.4),
        ]:
            block = fit_broad(state, ridge, strength, prior)
            trial = [(k, v.clone(), m) for k, v, m in rec]
            yield label, add_delta(trial, block), size((wire, block))
            del trial
        return
    if mode == "pair":
        err, peak, vd = pair_scores(rec, kv, queries(obj, kv, ids))
        for label, score, gain in [
            ("err", err, 1.0),
            ("blend", err, 0.7),
            ("peak", peak, 1.0),
            ("vd", vd, 1.0),
            ("balanced", err / err.mean(-1, True).clamp_min(1e-8).sqrt(), 0.8),
            ("mix", err * peak, 0.8),
        ]:
            block = pair_delta(rec, kv, score, count)
            trial = [(k.clone(), v.clone(), m) for k, v, m in rec]
            yield label, pair_apply(trial, block, gain), size((wire, block))
            del trial
        return
    raise ValueError(mode)


@torch.inference_mode()
def run(mode, num):
    model, tok = load()
    obj = control(model, tok)
    linked(obj)
    rows = []
    for tag, ix, ids in items(mode, num):
        n = ids.numel()
        _, kv, q = f.prefill(model, ids, 32)
        packet = obj.compress(kv, q, {"input_ids": ids, "context_length": n})
        wire = pack_wire(packet)
        count = capacity(wire, n)
        assert equal(packet, unpack_wire(wire))
        gold = labels(model, tok, tag, ix, kv, ids)
        obs = {}
        sizes = {}
        if tag == "race":
            obs["bf16"] = grade(model, tok, tag, kv, gold)
        for method, rec, cost in variants(obj, kv, ids, packet, wire, count, mode):
            obs[method] = grade(model, tok, tag, rec, gold)
            sizes[method] = cost
            if method != "project175":
                assert 176 * cost <= n * 147456
            del rec
        del kv, q
        rows.append(
            {
                "mode": tag,
                "ix": ix,
                "n": n,
                "wire": size(wire),
                "count": count,
                "size": sizes,
                "scores": obs,
            }
        )
        print(tag, ix, n, count, round(n * 147456 / size(wire), 2))
    finish(rows)


def report(job):
    rows = read(job)
    summarize(rows, job)
    print(
        "repacking",
        sum(r["n"] * 147456 for r in rows) / sum(r["wire"] for r in rows),
        min(r["count"] for r in rows),
        max(r["count"] for r in rows),
    )


if __name__ == "__main__":
    report(sys.argv[2]) if sys.argv[1] == "report" else run(
        sys.argv[1], int(sys.argv[2])
    )
