"""Full dev panel, including the unmodified, byte-matched production control."""

import json
import sys

import torch
from broad176 import broad_basis, fit_broad
from choose176 import final_choice, pilot
from online176 import measure, online_fit
from pair176 import pair_apply, pair_delta, pair_scores
from panel176 import (
    HERE,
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
from trial176 import equal
from wire176 import add_delta, pack_wire, unpack_wire

BROAD = {
    "weak": (0.4, 0.55, 0.0),
    "low": (0.04, 0.5, 0.0),
    "loose": (0.008, 0.4, 0.0),
    "fresh": (0.08, 1.0, 0.0),
    "raw": (0.2, 0.8, 1.0),
    "near": (0.015, 0.65, 0.4),
}
PAIR = {
    "err": ("err", 1.0),
    "blend": ("err", 0.7),
    "peak": ("peak", 1.0),
    "vd": ("vd", 1.0),
    "balanced": ("err/err.mean(-1,True).clamp_min(1e-8).sqrt()", 0.8),
    "mix": ("err*peak", 0.8),
}


def room(wire, n):
    return max(0, min(48, (147456 * n * 10 // 1766 - size(wire) - 4096) // (288 * 74)))


def make_blocks(obj, kv, ids, packet, mode, selection):
    wire = pack_wire(packet)
    assert equal(unpack_wire(wire), packet)
    count = room(wire, ids.numel())
    rec = obj.decompress(packet)
    blocks = {}
    if mode == "prompt":
        _, obs, full, tokens = measure(obj, kv, ids, True)
        blocks["online"] = (
            online_fit(obj, kv, rec, tokens, obs, full, count) if count else None
        )
    else:
        groups = queries(obj, kv, ids)
        state = broad_basis(rec, kv, groups, count)
        bkey, pkey = selection["broad"]["selected"], selection["pair"]["selected"]
        blocks["broad"] = fit_broad(state, *BROAD[bkey])
        err, peak, vd = pair_scores(rec, kv, groups)
        score = {
            "err": err,
            "blend": err,
            "peak": peak,
            "vd": vd,
            "balanced": err / err.mean(-1, True).clamp_min(1e-8).sqrt(),
            "mix": err * peak,
        }[pkey]
        blocks["pair"] = pair_delta(rec, kv, score, count)
    return wire, rec, blocks


def rebuild(rec, method, block, selection):
    if method == "pair":
        return pair_apply(
            [(k.clone(), v.clone(), m) for k, v, m in rec],
            block,
            PAIR[selection["pair"]["selected"]][1],
        )
    return add_delta([(k, v.clone(), m) for k, v, m in rec], block)


@torch.inference_mode()
def run():
    choice = pilot()
    print(choice)
    model, tok = load()
    obj = control(model, tok)
    rows = []
    for mode in ("direct", "delay"):
        for tag, ix, ids in items(mode, 15):
            n = ids.numel()
            _, kv, q = f.prefill(model, ids, 32)
            packet = obj.compress(kv, q, {"input_ids": ids, "context_length": n})
            wire, rec, blocks = make_blocks(obj, kv, ids, packet, tag, choice)
            gold = labels(model, tok, tag, ix, kv, ids)
            obs = {}
            if tag == "race":
                obs["bf16"] = grade(model, tok, tag, kv, gold)
            obs["project175"] = grade(model, tok, tag, rec, gold)
            sizes = {"project175": size(packet)}
            for method, block in blocks.items():
                cost = size((wire, block))
                assert 1766 * cost <= n * 1474560
                trial = rebuild(rec, method, block, choice)
                obs[method] = grade(model, tok, tag, trial, gold)
                sizes[method] = cost
                del trial
            rows.append(
                {
                    "mode": tag,
                    "ix": ix,
                    "n": n,
                    "wire": size(wire),
                    "count": room(wire, n),
                    "size": sizes,
                    "scores": obs,
                }
            )
            print(tag, ix, n, room(wire, n), round(n * 147456 / size(wire), 2))
            del kv, q, rec, blocks, packet
    finish(rows)


def report(job):
    rows = read(job)
    summarize(rows, job)
    choice = final_choice(job)
    print(choice)
    (HERE / "selection.json").write_text(json.dumps(choice, indent=2) + "\n")


if __name__ == "__main__":
    report(sys.argv[2]) if sys.argv[1] == "report" else run()
