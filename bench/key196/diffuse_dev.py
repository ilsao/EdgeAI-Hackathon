"""Redistribute errors in attention readout by changing the V product codes."""

import json
import sys
import zlib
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


def value_pull(kv, rec, mask, probes, echoes):
    # Accumulate the gradient on the product-coded rows. Prefix probabilities retain
    # the competing suffix mass, and a smooth coupling term bounds row interference.
    result = []
    for (key, value), (k, v, _), rows, fst, snd in zip(kv, rec, mask, probes, echoes):
        grad = torch.zeros_like(v[0], dtype=torch.float32)
        sq = grad[..., 0].clone()
        wt = sq.clone()
        for q, z in (fst, snd):

            def see(x, q=q, z=z):
                l = (q @ x[0].transpose(1, 2)).float() / 128**0.5
                return (l - torch.logaddexp(l.logsumexp(-1), z)[:, :, None]).exp()

            a = see(key)
            b = see(k)
            err = (a.bfloat16() @ value[0]).float() - (b.bfloat16() @ v[0]).float()
            grad += (b.transpose(1, 2).bfloat16() @ err.bfloat16()).float()
            sq += b.square().sum(1)
            wt += b.sum(1)
            del a, b
        result.append(torch.cat((grad[rows], sq[rows][:, None], wt[rows][:, None]), -1))
    return torch.cat(result)


def residual_codes(obj, data, kv, rec, probes, echoes):
    ((fields, side), extra), offset = data
    counts, edge, step, bits, kc, vc, gs = fields
    mask = (
        torch.from_numpy(
            np.unpackbits(np.frombuffer(zlib.decompress(bits.numpy()), dtype=np.uint8))
        )
        .cuda()
        .bool()
        .reshape(36, 8, -1)
    )
    pulled = value_pull(kv, rec, mask, probes, echoes)
    gains = torch.frombuffer(
        bytearray(zlib.decompress(gs.numpy())), dtype=torch.uint8
    ).cuda()
    vc = vc.cuda()
    g = (88 * torch.exp2((gains % 16).float() * 0.1)).round()[:, None] / 96
    small = vc.clone()
    large = vc.clone()
    revised = gains.clone()
    start = 0
    params = obj.params
    for i, sizes in enumerate(counts):
        for h, count in enumerate(sizes):
            if not count:
                continue
            sl = slice(start, start + count)
            start += count
            grad = pulled[sl, :128]
            sq = pulled[sl, 128:129]
            mass = pulled[sl, 129:130]
            # Local trust region, bounded between the diagonal and a mass majorizer.
            den = 0.75 * sq + 0.25 * mass + 0.006
            j = h + 8
            rot = params["rotate"][i, j].float()
            scale = params["scale"][i, j].float()
            target = grad @ params["basis"][i, j].float()
            old = obj.coordinates(i, j, 21, vc[sl])
            delta = (target * old).sum(1, True) / (
                den * old.square().sum(1, True) * g[sl]
            ).clamp_min(1.0e-10)
            shift = ((1 + delta.clamp(-0.3, 0.3)).log2() * 10).round().flatten()
            revised[sl] = (gains[sl] & 240) | ((gains[sl] % 16).float() + shift).clamp(
                0, 15
            ).byte()
            book = params["values"][i, h].float()
            a, _, c = book.shape
            norm = scale[: a * c].reshape(c, a).T[:, None, :].square()
            dirs = (target @ rot) / scale / (g[sl] * den)
            dirs = dirs[:, : a * c].reshape(count, c, a).permute(2, 0, 1)
            original = book[torch.arange(a, device=vc.device)[:, None], vc[sl].T.long()]
            wt = book * norm
            bias = (book * wt).sum(-1)[:, None]
            for output, rate in [(small, 0.45), (large, 1.0)]:
                x = original + rate * dirs
                output[sl] = (2 * (x @ wt.transpose(1, 2)) - bias).argmax(-1).T.byte()
    assert start == len(vc)
    for name, codes, amp in [
        ("amplitude", vc, revised),
        ("diffuse", small, gains),
        ("wide_step", large, gains),
    ]:
        encoded = (
            gs
            if amp is gains
            else torch.frombuffer(
                bytearray(zlib.compress(amp.cpu().numpy(), 1)), dtype=torch.uint8
            )
        )
        field = counts, edge, step, bits, kc, codes.cpu(), encoded
        yield name, (((field, side), extra), offset)


def variants(old, obj, kv, q, ids, row):
    data, wire, rec = inner(old, obj, kv, q, ids, row)
    n = ids.numel()
    g = obj.finalize.__globals__
    probes = g["future_queries"](obj, kv, ids)
    echoes = readbacks(obj, kv, ids)
    for name, trial in residual_codes(obj, data, kv, rec, probes, echoes):
        packet = g["pack_exact"](obj, trial, None)
        room = 1474560 * n // 1854 - size(packet) - 4864
        if room < 0:
            packet = wire
            trial = data
            room = 1474560 * n // 1854 - size(packet) - 4864
        if room <= 2560:
            yield name, rec, size(wire)
            continue
        live = obj.recover(trial)
        cov = collect(live, kv, probes) + collect(live, kv, echoes)
        block = lowrank(cov, room, 2.0)
        live = apply(live, block, 1.0)
        yield name, live, size((packet[0], block, False))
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
    (HERE / "results" / "diffuse.json").write_text(
        json.dumps(result, indent=2, allow_nan=False) + "\n"
    )


if __name__ == "__main__":
    if len(sys.argv) == 1:
        test(15)
    else:
        report(sys.argv[1])
