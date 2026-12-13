"""Calibrated cross-layer KV prediction on the fixed dev panel."""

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


from cross_dev import cross_layers
from cross_fit import unpack
from cross_train import folder
from shared185 import OLD


def transfer_tests(kv, layers, pred, probes, echoes):
    rows = []
    for (k, v), (kh, vh, _), (kp, vp, _), fst, snd in zip(
        kv, layers, pred, probes, echoes
    ):
        family = []
        for q, z in (fst, snd):

            def read(keys, q=q, z=z):
                t = (q @ keys[0].transpose(1, 2)).float() / 128**0.5
                return t - torch.logaddexp(t.logsumexp(-1), z)[:, :, None]

            # KL improvement between original and corrected Keys, including
            # the aggregate probability of the competing suffix.
            a = read(k).exp()
            expected = (a.bfloat16() @ v[0]).float()

            def compare(key, val, a=a, expected=expected, read=read):
                logp = read(key)
                p = logp.exp()
                suffix = (1 - p.sum(-1)).clamp_min(1.0e-7)
                logprob = (a * logp).sum(-1) + (1 - a.sum(-1)).clamp_min(
                    0
                ) * suffix.log()
                err = (expected - (p.bfloat16() @ val[0]).float()).square().mean(-1)
                return err, logprob

            e0, l0 = compare(kh, vh)
            e1, l1 = compare(kp, vp)
            d = e0 - e1
            family.append(
                torch.stack((d.sum(1), d.square().sum(1), (l1 - l0).sum(1)), -1)
            )
            del a
        rows.append(torch.stack(family, 1))
    tests = torch.stack(rows)
    gain, square, likelihood = tests.unbind(-1)
    net = gain.sum(-1)
    return {
        "net": net > 0,
        "consistent": (gain.amin(-1) > 0) & (likelihood.sum(-1) > 0),
        "margin": net > square.sum(-1).sqrt(),
    }


def record_choice(wire, choice):
    # The sign bit of the offset magnitudes carries one Boolean per KV head.
    off = list(wire[-1])
    off[1] = torch.where(choice.cpu().unsqueeze(-1), -off[1], off[1])
    return (*wire[:-1], tuple(off))


def read_choice(wire):
    off = list(wire[-1])
    choose = off[1].signbit().squeeze(-1).cuda()
    off[1] = off[1].abs()
    return (*wire[:-1], tuple(off)), choose


def insert(layers, pred, choice):
    return [
        (
            torch.where(keep[:, None, None], kh, k),
            torch.where(keep[:, None, None], vh, v),
            m,
        )
        for (k, v, m), (kh, vh, _), keep in zip(layers, pred, choice)
    ]


def variants(old, obj, kv, q, ids, row, params):
    g = obj.finalize.__globals__
    data, wire, rec = inner(old, obj, kv, q, ids, row)
    n = ids.numel()
    room = 1474560 * n // 1854 - size(wire) - 4864
    packed = g["compact_wire"](obj, wire[0], data)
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
        del cov
        rec = apply(rec, block, 1.0)
    sizeb = size((packed, compact, False))
    new = cross_layers(obj, data, rec, params)
    if room > 2560:
        rules = transfer_tests(kv, rec, new, probes, echoes)
    else:
        rules = {
            k: torch.zeros(36, 8, device="cuda", dtype=torch.bool)
            for k in ["net", "consistent", "margin"]
        }
    for name, choice in rules.items():
        wire = record_choice(packed, choice)
        cost = size((wire, compact, False))
        assert cost == sizeb
        restored, active = read_choice(wire)
        assert torch.equal(active, choice) and torch.equal(
            restored[-1][1], packed[-1][1]
        )
        yield name, insert(rec, new, active), cost


@torch.inference_mode()
def test(count, job):
    model, tok = load()
    obj = f.codec(OLD.parent / "spectrum197/compress.py", 1, model, tok)
    reference = unpack(torch.load(folder(job) / "cross.pt", weights_only=True))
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
    (HERE / "results" / "select.json").write_text(
        json.dumps(result, indent=2, allow_nan=False) + "\n"
    )


if __name__ == "__main__":
    if sys.argv[1] == "test":
        test(15, sys.argv[2])
    else:
        report(sys.argv[2])
