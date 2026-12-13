"""Paired qualification on dev. Replay scores are shared solely within development."""

import json
import sys

import torch
from cache185 import key
from online185 import apply_patch, shortlist
from pair176 import pair_delta
from panel176 import grade, items, labels, load, size
from pilot185 import prepared, report
from probes import queries
from refine185 import feedback, setup
from shared185 import f, folder, predecessor
from study185 import fallback_weight, pair_options
from two185 import compact_add, compact_pair


def run_delay(obj, kit, kv, q, ids, row):
    glob = kit.finalize.__globals__
    data = obj.inner_packet(row["packet"])
    wire = glob["wire185"](kit, data)
    n = ids.numel()
    count = fallback_weight(n, wire)
    if count < 3:
        from budget185 import alt, context

        obj.params.update({k: kit.params[k] for k in ["center", "enc", "dec"]})
        data, _, _ = alt(obj, kv, ids, row, context(obj, kv, q, ids, row), 16, -46 * n)
        wire = glob["wire185"](kit, data)
        count = fallback_weight(n, wire)
    assert count > 0
    rec = kit.recover(data)
    probe = queries(obj, kv, ids)
    options = pair_options(rec, kv, probe)
    for name in ["peak", "balanced", "value"]:
        block = pair_delta(rec, kv, options[name], count)
        yield name, apply_patch(rec, block), (wire, block, False)
    for name in ("peak", "balanced"):
        block = compact_pair(rec, kv, options[name], count)
        out = compact_add([(k.clone(), v.clone(), m) for k, v, m in rec], block)
        yield name + "_two", out, (wire, block, False)
        del out
    choices = shortlist(obj, kv, ids, rec, count, probe)
    for name, group, alpha in [
        ("broad", [choices[0], *choices[3:]], 0.5),
        ("teacher", choices, 1.0),
    ]:
        _a, _b, block = min(group, key=lambda r: r[0] * alpha + r[1] * (1 - alpha))
        yield name, apply_patch(rec, block), (wire, block, False)


def direct(kit, kv, q, ids, row):
    kit.importance = lambda *_: row["scores"].cuda()
    packet = kit.compress(kv, q, {"input_ids": ids, "context_length": ids.numel()})
    return kit.decompress(packet), packet


@torch.inference_mode()
def run():
    model, tok = load()
    obj = predecessor(model, tok)
    kit = setup(obj)
    glob = kit.finalize.__globals__
    glob["pursue"] = lambda state, n, r, encode: feedback(state, n, r)
    results = []
    for mode in ["delay", "direct"]:
        for tag, ix, ids in items(mode, 15):
            source = (
                "1024266" if (folder("1024266") / key(tag, ix)).exists() else "1024571"
            )
            row = prepared(source, tag, ix, ids)
            n = ids.numel()
            torch.cuda.reset_peak_memory_stats()
            start = f.seconds()
            _, kv, q = f.prefill(model, ids, 32)
            values = {"fit176": row["fit176"]}
            costs = {"fit176": size(row["packet"])}
            if tag == "race":
                values["bf16"] = row["bf16"]
            gold = labels(model, tok, tag, ix, kv, ids)
            if tag == "prompt" or row["weight"] >= 0.5:
                layers, packet = direct(kit, kv, q, ids, row)
                result = grade(model, tok, tag, layers, gold)
                for name in (
                    ["feedback"]
                    if tag == "prompt"
                    else [
                        "peak",
                        "balanced",
                        "value",
                        "peak_two",
                        "balanced_two",
                        "broad",
                        "teacher",
                    ]
                ):
                    costs[name] = size(packet)
                    values[name] = result
                del layers, packet
            else:
                for name, layers, packet in run_delay(obj, kit, kv, q, ids, row):
                    values[name] = grade(model, tok, tag, layers, gold)
                    costs[name] = size(packet)
                    del layers, packet
            assert all(
                1851 * b <= 1474560 * n for k, b in costs.items() if k != "fit176"
            )
            peak = round(torch.cuda.max_memory_allocated() / 2**30, 2)
            assert not f.hooks(model)
            print(tag, ix, n, round(f.seconds() - start, 2), peak, flush=True)
            extras = {
                k: {"direct": int(row["weight"] >= 0.5)} for k in costs if k != "fit176"
            }
            results.append(
                {
                    "mode": tag,
                    "ix": ix,
                    "n": n,
                    "scores": values,
                    "size": costs,
                    "extras": extras,
                    "peak": peak,
                }
            )
            del kv, q, row, gold
        (folder() / f"panel-{f.shard}.json").write_text(
            json.dumps(results, allow_nan=False)
        )
    (folder() / f"full-{f.shard}.json").write_text(json.dumps(results, allow_nan=False))


if __name__ == "__main__":
    if sys.argv[1] == "run":
        run()
    elif f.shard == 0:
        report(sys.argv[2], "full")
