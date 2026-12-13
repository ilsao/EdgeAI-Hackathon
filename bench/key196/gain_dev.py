"""Budgeted scalar corrections per head and position with delayed questions."""

import json
import sys
from pathlib import Path

import numpy as np
import splits
import torch
from augment import readbacks
from fd import codec, f, inner, items, load, predecessor, scores_row, size
from full import apply, collect, lowrank
from panel176 import grade, labels
from probe_select import loc as prior
from real185 import score_group
from transfer_dev import loc as baseline
from transfer_dev import text_scores

HERE = Path(__file__).resolve().parent


def loc(job, i):
    d = f.WORK / "key196" / str(job)
    d.mkdir(exist_ok=True, parents=True)
    return d / f"{i}.json"


def key_terms(kv, rec, probes):
    # Diagonal Gauss-Newton problem in the token-wise logit gain.
    moments = []
    for (key, _), (k, _, _), (q, z) in zip(kv, rec, probes):
        a = (q @ key[0].transpose(1, 2)).float() / 128**0.5
        b = (q @ k[0].transpose(1, 2)).float() / 128**0.5

        def mass(x, suffix=z):
            return (x - torch.logaddexp(x.logsumexp(-1), suffix)[:, :, None]).exp()

        pa = mass(a)
        pb = mass(b)
        # Keep a first-order derivative of cross entropy as a second estimator.
        grad = ((pa - pb) * b).sum(1)
        w = (pa + pb) * 0.5
        lx = ((a - b).clamp(-4, 4) * b * w).sum(1)
        xx = (b.square() * w).sum(1)
        h = (pb * (1 - pb) * b.square()).sum(1)
        moments.append(torch.stack([lx, xx, grad, h]))
        del pa, pb, a, b, w
    return torch.stack(moments, 1)


def scalar_keys(stats, room, loss, shrink):
    lx, xx, grad, h = stats
    # Clip shifts and regularize small estimated denominators.
    if loss == "logit":
        num, den = lx, xx + 0.5
    else:
        num, den = grad, h + 0.2 * xx + 0.5
    delta = (num / den).clamp(-0.25, 0.25) * shrink
    q = (delta * 512).round().clamp(-128, 127)
    step = q / 512
    gain = (2 * num - den * step) * step
    gain[:, :, :4] = gain[:, :, -4:] = -1.0
    budget = min(3 * gain.size(-1), max(0, (room - 512) // 4))
    chosen = gain.flatten().topk(budget, sorted=False).indices
    chosen = chosen[gain.flatten()[chosen] > 1.0e-6].sort().values
    packed = (chosen << 8) | (q.flatten()[chosen].long() & 255)
    return packed.int().cpu()


def restore_gain(layers, packed):
    if packed is None or not len(packed):
        return layers
    n = layers[0][0].size(2)
    cuts = np.searchsorted(packed.numpy() >> 8, np.arange(37) * 8 * n)
    idx = packed.cuda()
    pos = (idx >> 8) % (8 * n)
    gain = 1 + (idx & 255).to(torch.int8).float() / 512
    h, t = pos // n, pos % n
    for i, (keys, _, _) in enumerate(layers):
        if cuts[i] == cuts[i + 1]:
            continue
        s = slice(cuts[i], cuts[i + 1])
        keys[0, h[s], t[s]] = (keys[0, h[s], t[s]].float() * gain[s, None]).bfloat16()
    return layers


def variants(old, obj, kv, q, ids, row):
    _, wire, rec = inner(old, obj, kv, q, ids, row)
    n = ids.numel()
    g = obj.finalize.__globals__
    room = 1474560 * n // 1854 - size(wire) - 4864
    probes = g["future_queries"](obj, kv, ids)
    echoes = readbacks(obj, kv, ids)
    stats = key_terms(kv, rec, probes) + key_terms(kv, rec, echoes)
    for name, kind, shrink in [
        ("logit", "logit", 1.0),
        ("half", "logit", 0.5),
        ("entropy", "ce", 1.0),
    ]:
        if room <= 2560:
            yield name, rec, size(wire)
            continue
        gains = scalar_keys(stats, room // 6, kind, shrink)
        live = restore_gain([(k.clone(), v.clone(), m) for k, v, m in rec], gains)
        cov = collect(live, kv, probes) + collect(live, kv, echoes)
        block = lowrank(cov, room - 4 * len(gains) - 512, 2.0)
        live = apply(live, block, 1.0)
        yield name, live, size((wire[0], block, False, gains))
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
    (HERE / "results" / "gain.json").write_text(
        json.dumps(result, indent=2, allow_nan=False) + "\n"
    )


if __name__ == "__main__":
    if len(sys.argv) == 1:
        test(15)
    else:
        report(sys.argv[1])
