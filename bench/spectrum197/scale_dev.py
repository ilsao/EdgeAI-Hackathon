"""Optimize the four existing scales at each position with delayed questions."""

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
from thermal_dev import groups


def responses(k, v, kh, vh, fst, snd):
    key_grad = torch.zeros_like(k[0], dtype=torch.float32)
    value_grad = torch.zeros_like(v[0], dtype=torch.float32)
    key_curv = key_grad[:, :, 0].clone()
    value_curv = key_curv.clone()
    for q, z in (fst, snd):

        def read(y, q=q, z=z):
            l = (q @ y[0].transpose(1, 2)).float() / 128**0.5
            return (l - torch.logaddexp(l.logsumexp(-1), z)[:, :, None]).exp()

        a = read(k)
        b = read(kh)
        diff = (a.bfloat16() @ v[0]).float() - (b.bfloat16() @ vh[0]).float()
        key_grad += ((a - b).bfloat16().transpose(1, 2) @ q).float() / 128**0.5
        value_grad += (b.transpose(1, 2).bfloat16() @ diff.bfloat16()).float()
        key_curv += ((a + b) * 0.5 * q.float().square().mean(-1, True) / 128).sum(1)
        value_curv += 0.75 * b.square().sum(1) + 0.25 * b.sum(1)
        del a, b
    return key_grad, value_grad, key_curv, value_curv


def scale_stats(obj, data, layers, kv, local, probes, echoes):
    g = obj.finalize.__globals__
    who = groups(data)
    params = obj.params
    x = (g["normalized"](obj, data[0][0][1]) * params["sigma"]).bfloat16()
    n = len(x)
    pos = torch.arange(n, device=x.device)
    x = x.reshape(n, 4, 64).transpose(0, 1)
    sums = torch.zeros((3, n, 4, 5), device=x.device)
    importance = obj.select(local, 0.5).clamp_min(0)
    for j, ((k, v), (kh, vh, _), fst, snd) in enumerate(
        zip(kv, layers, probes, echoes)
    ):
        basis = params["map"][j].T.reshape(4, 64, -1)
        u = (x @ basis).view(4, n, 16, 128).permute(2, 1, 0, 3)
        u = (u.float() * params["rms"][j, :, None, None, :]).reshape(16, n * 4, 128)
        basis = (u @ params["inverse"][j].float()).view(16, n, 4, 128)
        del u
        dk, dv, h, w = responses(k, v, kh, vh, fst, snd)
        # Reconstructed scales affect both K and V. Treat the other calibration
        # operations as fixed while taking this local step.
        rel = importance[j] / importance[j, :, 4:-4].mean(1, True).clamp_min(1.0e-9)
        rel = rel.clamp(0.1, 24.0).sqrt()
        m = who[j]
        for part, d, curv, orig, live, shrink in [
            (0, dk, h, k, kh, 0.70),
            (1, dv, w, v, vh, 0.85),
        ]:
            z = basis[part * 8 : (part + 1) * 8]
            z = (
                z
                * torch.where(m == 1, 1.0, torch.where(m == 0, shrink, 0.0))[
                    :, :, None, None
                ]
            )
            err = orig[0].float() - live[0].float()
            if not part:
                err = g["rotary"](err, pos, True)
                d = g["rotary"](d, pos, True)
            var = orig[0, :, 4:-4].float().var(1).mean(1).clamp_min(1.0e-8)
            s = var[:, None, None, None]
            gram = z @ z.transpose(-1, -2)
            normal = z @ err[:, :, :, None]
            sums[0] += (torch.cat([gram, normal], 3) * rel[:, :, None, None] / s).sum(0)
            target = z @ d[:, :, :, None]
            block = torch.cat([gram * curv[:, :, None, None], target], 3)
            sums[1 + part] += (block / s if part else block).sum(0)
        del basis, z, gram, normal, block, target
    return sums


def options(sums):
    # Normalize by the mean per-document trace so ridge strength does not
    # depend on the absolute units of a layer or the prompt length.
    trace = sums[:, :, :, :4].diagonal(dim1=-1, dim2=-2).mean(-1)
    unit = trace[:, 4:-4].mean(1).clamp_min(1.0e-7)
    raw, key, value = (sums / unit[:, None, None, None]).unbind(0)
    eye = torch.eye(4, device=sums.device)
    for name, gram in [
        ("local", raw),
        ("readout", value + 0.2 * raw),
        ("joint", 0.5 * key + value + 0.2 * raw),
    ]:
        xx = gram[:, :, :4]
        xy = gram[:, :, 4:]
        lam = 0.5 + 0.7 * xx.diagonal(dim1=-2, dim2=-1).mean(-1)
        a = torch.linalg.solve_ex(xx + lam[:, None, None] * eye, xy)[0].squeeze(-1)
        yield name, a.clamp(-0.06, 0.06)


def variants(old, obj, kv, q, ids, row):
    data, wire, rec = inner(old, obj, kv, q, ids, row)
    n = ids.numel()
    g = obj.finalize.__globals__
    room = 1474560 * n // 1854 - size(wire) - 4864
    if room <= 2560:
        for name in ("local", "readout", "joint"):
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
    sums = scale_stats(obj, data, layers, kv, row["scores"].cuda(), probes, echoes)
    del cov, probes, echoes, layers, rec
    indices, step = data[0][0][1]
    for name, delta in options(sums):
        new_step = (step.cuda().float() * (1 + delta)).half().cpu()
        revised = g["replace"](data, (indices, new_step))
        coded = list(wire[0])
        coded[4] = g["scale_encode"](data[0][0][0][2], new_step, data[0][1][2])
        packed = g["compact_wire"](obj, tuple(coded), revised)
        live = apply(obj.recover(revised), block, 1.0)
        yield name, live, size((packed, compact, False))
        del live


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
    (HERE / "results" / "scales.json").write_text(
        json.dumps(result, indent=2, allow_nan=False) + "\n"
    )


if __name__ == "__main__":
    if len(sys.argv) == 1:
        test(15)
    else:
        report(sys.argv[1])
