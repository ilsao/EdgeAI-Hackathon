"""Delayed-query screening of optional INT4 refinement planes on development data."""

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
    d = f.WORK / "refine198" / str(job)
    d.mkdir(exist_ok=True, parents=True)
    return d / f"{i}.json"


from shared185 import OLD


def split_planes(error, sigma, gain, budget):
    # Each optional group: 8 bytes of signs + 2 bytes scale + 2 bytes flat index.
    n = len(error)
    slots = min((budget - 1792) // 12, 4 * (n - 8))
    if slots <= 0:
        return None
    x = error.view(n, 4, 64)
    w = sigma.float().square().view(1, 4, 64)
    scale = (x.abs() * w).sum(2) / w.sum(2).clamp_min(1.0e-12)
    energy = scale.square() * w.sum(2) * gain[:, None]
    energy[:4] = energy[-4:] = -1
    idx = energy.flatten().topk(slots, sorted=False).indices.sort().values
    bits = (x.flatten(0, 1)[idx] >= 0).byte().cpu().numpy()
    values = torch.from_numpy(np.packbits(bits, axis=1))
    return idx.short().cpu(), scale.flatten()[idx].half().cpu(), values


def refine(x, plane):
    idx, scale, values = plane
    take = idx.cuda().long() & 65535
    sign = (
        torch.from_numpy(np.unpackbits(values.numpy(), axis=1)).cuda().float() * 2 - 1
    )
    x = x.view(-1, 64)
    x[take] += sign * scale.cuda().float()[:, None]
    return x.view(-1, 256)


def project(obj, side):
    code, step = side[:2]
    z = code.cuda()
    x = torch.stack([z % 16, z // 16], -1).view(*step.shape, 64)
    x = ((x.float() - 7) * step.cuda()[:, :, None]).flatten(1)
    if len(side) == 3:
        x = refine(x, side[2])
    return (x * obj.params["sigma"]).bfloat16()


def predicted(obj, side):
    y = project(obj, side)
    n = len(y)
    pos = torch.arange(n, device=y.device)
    for i in range(36):
        z = (y @ obj.params["map"][i].T).view(n, 16, 128).transpose(0, 1)
        x = (z.float() * obj.params["rms"][i, :, None]) @ obj.params["inverse"][
            i
        ].float()
        yield rotary(x[:8], pos), x[8:]


def shared(obj, side):
    y = project(obj, side)
    for i in range(36):
        z = (y @ obj.params["map"][i].T).view(len(y), 16, 128).transpose(0, 1)
        yield (z.float() * obj.params["rms"][i, :, None]) @ obj.params["inverse"][
            i
        ].float()


def variants(old, obj, kv, q, ids, row, reference):
    global rotary
    g = obj.finalize.__globals__
    rotary = g["rotary"]
    g.update(predicted=predicted, shared=shared)
    data, wire, rec = inner(old, obj, kv, q, ids, row)
    n = ids.numel()
    room = 1474560 * n // 1854 - size(wire) - 4864
    packed = g["compact_wire"](obj, wire[0], data)
    prior_wire = reference.finalize.__globals__["compact_wire"](
        reference, wire[0], data
    )
    # Start with the closest already validated rate as the hard per-page limit.
    budget = max(0, int((size(prior_wire) - size(packed)) * 0.6))
    names = ("round", "salient", "residual")
    block = None
    compact = None
    if room > 2560:
        probes = g["future_queries"](obj, kv, ids)
        echoes = readbacks(obj, kv, ids)
        cov = collect(rec, kv, probes) + collect(rec, kv, echoes)
        block = lowrank(cov, room, 2.0)
        heads, off, (code, s) = block
        compact = (
            heads,
            off,
            (g["best_compress"](code) if code.numel() else (False, code), s),
        )
        del probes, echoes, cov
    final = apply(rec, block, 1.0) if block is not None else rec
    prior_size = size((prior_wire, compact, False))
    current = size((packed, compact, False))
    if budget < 2048:
        for name in names:
            yield name, final, current
        return
    scores = row["scores"].cuda()
    x = data[0][0][1]
    initial = g["encode"](obj, kv)
    before = obj.recover(g["replace"](data, initial))
    step = g["directions"](obj, kv, before, scores)
    del before
    exact = g["normalized"](obj, initial) + 0.35 * step
    assert all(torch.equal(a, b) for a, b in zip(g["lloyd"](exact), x))
    rounding = exact - g["normalized"](obj, x)
    residual = 0.35 * g["directions"](obj, kv, final, scores)
    del rec, final
    weight = obj.select(scores, 0.5).clamp_min(0).mean((0, 1))
    weight = (weight / weight.mean().clamp_min(1.0e-9)).clamp(0.1, 10.0)
    for name, target, gain in zip(
        names, (rounding, rounding, residual), (torch.ones_like(weight), weight, weight)
    ):
        plane = split_planes(target, obj.params["sigma"], gain, budget)
        assert plane is not None
        cost = size((packed, compact, False, plane))
        assert cost <= prior_size
        augmented = g["replace"](data, (*x, plane))
        live = obj.recover(augmented)
        if block is not None:
            live = apply(live, block, 1.0)
        yield name, live, cost
        del live


@torch.inference_mode()
def test(count):
    model, tok = load()
    obj = f.codec(OLD.parent / "spectrum197/compress.py", 1, model, tok)
    reference = f.codec(OLD.parent / "key196/compress.py", 1, None, None)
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
        for name, layers, cost in variants(old, obj, kv, q, ids, row, reference):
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
    (HERE / "results" / "planes.json").write_text(
        json.dumps(result, indent=2, allow_nan=False) + "\n"
    )


if __name__ == "__main__":
    if len(sys.argv) == 1:
        test(15)
    else:
        report(sys.argv[1])
