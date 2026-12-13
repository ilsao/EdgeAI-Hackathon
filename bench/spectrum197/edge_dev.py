"""Re-estimate quantized boundary Values after residual projection."""

import json
import sys
from pathlib import Path

import numpy as np
import splits
import torch
from augment import readbacks
from fd import f, inner, items, load, predecessor, scores_row, size
from full import apply, collect, lowrank
from panel176 import grade, labels
from probe_select import loc as prior
from real185 import score_group
from transfer_dev import loc as baseline
from transfer_dev import text_scores

HERE = Path(__file__).resolve().parent


def loc(job, i):
    d = f.WORK / "spectrum197" / str(job)
    d.mkdir(exist_ok=True, parents=True)
    return d / f"{i}.json"


from shared185 import OLD


def edge_residual(layers, kv, probes, echoes):
    # Query-wise regression on the actual decoded attention after low-rank fitting.
    all_rows = []
    for (kh, vh, _), (k, v), fst, snd in zip(layers, kv, probes, echoes):
        records = []
        for q, z in (fst, snd):

            def read(y, q=q, z=z):
                x = (q @ y[0].transpose(1, 2)).float() / 128**0.5
                return (x - torch.logaddexp(x.logsumexp(-1), z)[:, :, None]).exp()

            a, b = read(k), read(kh)
            err = (a.bfloat16() @ v[0]).float() - (b.bfloat16() @ vh[0]).float()
            x = torch.cat((b[:, :, :4], b[:, :, -4:]), 2)
            records.append(x.transpose(1, 2) @ torch.cat([x, err], 2))
            del a, b
        all_rows.append(torch.stack(records))
    return torch.stack(all_rows, 1)


def offsets(data, stats, rule):
    (((fields, side), detail), shift) = data
    counts, edge, s, *rest = fields
    old = edge[:, 1].cuda().float()
    step = s[:, 1].cuda().float()
    a, b = stats.split([8, 128], -1)
    gate = torch.ones(8, device=b.device)
    if rule == "sink":
        gate[4:] = 0
    mat = a.sum(0) * gate[:, None] * gate
    strength = 2.0 + 0.05 * mat.diagonal(dim1=-2, dim2=-1).sum(-1)
    rhs = b.sum(0) * gate[:, None]
    adjust = torch.linalg.solve_ex(
        mat + torch.eye(8, device=b.device) * strength[..., None, None], rhs
    )[0]
    units = (adjust / step).round().nan_to_num().clamp(-8, 8)
    new = (old + units).clamp(-127, 127)
    delta = (new - old) * step
    # Check both independently after integer rounding.
    reduce = ((2 * b - a @ delta) * delta).sum((-2, -1))
    good = reduce.amin(0) > 0 if rule != "joint" else reduce.sum(0) > 0
    revised = edge.clone()
    revised[:, 1] = torch.where(good[..., None, None], new, old).to(torch.int8).cpu()
    return ((((counts, revised, s, *rest), side), detail), shift)


def variants(old, obj, kv, q, ids, row):
    data, wire, rec = inner(old, obj, kv, q, ids, row)
    n = ids.numel()
    g = obj.finalize.__globals__
    room = 1474560 * n // 1854 - size(wire) - 4864
    if room <= 2560:
        for name in ("sink", "agree", "joint"):
            yield name, rec, size((wire[0], None, False))
        return
    probes = g["future_queries"](obj, kv, ids)
    echoes = readbacks(obj, kv, ids)
    cov = collect(rec, kv, probes) + collect(rec, kv, echoes)
    block = lowrank(cov, room, 2.0)
    layers = apply(rec, block, 1.0)
    heads, off, (code, s) = block
    compact = (
        heads,
        off,
        (g["best_compress"](code) if code.numel() else (False, code), s),
    )
    stats = edge_residual(layers, kv, probes, echoes)
    del cov, probes, echoes
    for name in ["sink", "agree", "joint"]:
        revised = offsets(data, stats, name)
        coded = list(wire[0])
        _, edge, s, *_ = revised[0][0][0]
        coded[1] = g["boundary_pack"](
            edge, obj.params["center"], obj.params["predictor"], n, s
        )
        packed = g["compact_wire"](obj, tuple(coded), revised)
        edges = (edge[:, 1].cuda().float() * s[:, 1].cuda()).bfloat16()
        for i, (_, v, _) in enumerate(layers):
            v[0, :, :4] = edges[i, :, :4]
            v[0, :, -4:] = edges[i, :, 4:]
        yield name, layers, size((packed, compact, False))


@torch.inference_mode()
def test(count):
    model, tok = load()
    obj = f.codec(OLD.parent / "key196/compress.py", 1, model, tok)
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
    (HERE / "results" / "edge.json").write_text(
        json.dumps(result, indent=2, allow_nan=False) + "\n"
    )


if __name__ == "__main__":
    if len(sys.argv) == 1:
        test(15)
    else:
        report(sys.argv[1])
