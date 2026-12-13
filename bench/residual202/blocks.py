"""Paired residual refresh diagnostics on the existing fixed development panels."""

import json
import sys
from pathlib import Path

import numpy as np
import splits
import torch
from fd import f, inner, items, load, predecessor, scores_row, size
from panel176 import grade, labels
from probe_select import loc as prior
from real185 import score_group
from transfer_dev import loc as baseline
from transfer_dev import text_scores

HERE = Path(__file__).resolve().parent


from displace import refresh
from fusion import compact_block
from screen import KIND
from screen import loc as path
from select_dev import loc as previous
from shared185 import OLD


def loc(job, i):
    return path(job, "blocks", i)


def variants(old, obj, kv, q, ids, row, names):
    g = obj.finalize.__globals__
    start = f.seconds()
    data, wire, rec = inner(old, obj, kv, q, ids, row)
    n = ids.numel()
    room = 1474560 * n // 1854 - size(wire) - 4864
    packed = g["compact_wire"](obj, wire[0], data)
    block = None
    if room > 2560:
        probes = g["future_queries"](obj, kv, ids)
        echoes = g["readbacks"](obj, kv, ids)
        cov = g["collect"](rec, kv, probes) + g["collect"](rec, kv, echoes)
        block = compact_block(g, cov, room)
        rec = g["apply"](rec, block, 1.0)
        pred = g["cross_layers"](obj, data, rec, g["transfer_weights"](obj.params))
        select = g["transfer_tests"](kv, rec, pred, probes, echoes)
        packed = g["record_choice"](packed, select)
        rec = g["insert"](rec, pred, select)
        del pred, cov, probes, echoes
    packet = (packed, block, False)
    for key, layers, cost, info in refresh(
        obj, kv, rec, row["scores"].cuda(), data, packet, names
    ):
        yield key, layers, cost, f.seconds() - start, info
        start = f.seconds()


@torch.inference_mode()
def test(count, job):
    model, tok = load()
    obj = f.codec(OLD.parent / "refine198/compress.py", 1, model, tok)
    reference = job.split(",")
    old = predecessor(model, tok)
    rows = splits.fixed_batch("dev")
    output = []
    for tag, ix, ids in items("delay", count):
        n = ids.numel()
        row = scores_row(tag, ix, ids)
        assert row["weight"] < 0.5
        torch.cuda.reset_peak_memory_stats()
        start = f.seconds()
        _, kv, q = f.prefill(model, ids, 32)
        if tag == "race":
            gold = labels(model, tok, tag, ix, kv, ids)
        else:
            assert rows[ix]["cut"] == n
            s, limit = torch.load(f.tmp / f"suffix{ix}", weights_only=True)
        record = {"tag": tag, "ix": ix, "n": n, "cost": {}, "metrics": {}}
        for name, layers, cost, elapsed, info in variants(
            old, obj, kv, q, ids, row, reference
        ):
            record.setdefault("stats", {})[name] = info
            record["elapsed"] = elapsed
            record["peak"] = torch.cuda.max_memory_allocated() / 2**30
            assert cost * 1750 <= n * 1474560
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
    prev = [
        r for i in range(16) for r in json.loads(previous("1026904", i).read_bytes())
    ]
    for r, y, z, t in zip(data, ref, anchors, prev, strict=True):
        fields = ("tag", "ix", "n") + (("id",) if r["tag"] == "delayed" else ())
        assert all(r[k] == y[k] == z[k] == t[k] for k in fields)
        for key in ["metrics", "cost"]:
            r[key]["consistent"] = t[key]["consistent"]
            r[key]["equal"] = z[key]["equal"]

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
        tab["fitted"] = sum(r["stats"].get(name, {}).get("fits", 0) for r in data)
        result["arms"][name] = tab
    result.update(peak=max(r["peak"] for r in data))
    print(result)
    (HERE / "results" / "blocks.json").write_text(
        json.dumps(result, indent=2, allow_nan=False) + "\n"
    )


if __name__ == "__main__":
    if sys.argv[1] == "test":
        test(15, ",".join(KIND[2:]))
    else:
        report(sys.argv[2])
