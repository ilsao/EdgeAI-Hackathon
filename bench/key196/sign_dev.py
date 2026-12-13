"""Sign-magnitude corrections after the low-rank fit with delayed questions."""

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


from thermal_dev import groups


def sample_queries(kv, probes):
    scores = []
    for (k, v), (q, z) in zip(kv, probes):
        logits = (q @ k[0].transpose(1, 2)).float() / 128**0.5
        total = logits.logsumexp(-1)
        prob = (logits - total[:, :, None]).exp()
        peak = (prob * (total - z).sigmoid()[:, :, None]).amax(1)
        strength = v[0].float().norm(dim=-1)
        scores.append(peak * strength / strength.mean().clamp_min(1e-6))
    return torch.stack(scores)


def ranking(obj, kv, layers, mask, local, peak):
    errors = []
    for (_, v), (_, y, _) in zip(kv, layers):
        delta = v[0].float() - y[0].float()
        saved = (delta.abs().mean(-1) * 128**0.5) / v[0].float().norm(dim=-1).clamp_min(
            1.0e-6
        )
        errors.append(saved)
    gain = torch.stack(errors).clamp_max(2)
    replay = obj.select(local, 0.5).clamp_min(0)
    return tuple(
        (s * gain).masked_fill_(~mask, -1.0)
        for s in (replay, peak, (replay * peak).sqrt())
    )


def sign_packet(kv, layers, score, free):
    n = score.shape[-1]
    count = max(0, (free - 1280) // 22)
    ix = score.flatten().topk(count, sorted=False).indices.sort().values
    cuts = torch.bincount(ix // (8 * n), minlength=36).tolist()
    rows = []
    for (_, v), (_, y, _), indices in zip(kv, layers, ix.split(cuts)):
        h, t = (indices // n) % 8, indices % n
        rows.append(v[0, h, t].float() - y[0, h, t].float())
    diff = torch.cat(rows)
    amp = diff.abs().mean(-1, True).half().cpu()
    packed = torch.from_numpy(np.packbits((diff > 0).cpu().numpy(), axis=1))
    return ix.int().cpu(), amp, packed


def sign_apply(layers, side):
    ix, amp, packed = side
    n = layers[0][0].size(2)
    bounds = np.searchsorted(ix.numpy(), np.arange(37) * (8 * n))
    ix = ix.cuda().long()
    h, t = (ix // n) % 8, ix % n
    direction = (
        torch.from_numpy(np.unpackbits(packed.numpy(), axis=1)).cuda().float() * 2 - 1
    )
    delta = direction * amp.cuda()
    for j, (_, v, _) in enumerate(layers):
        part = slice(bounds[j], bounds[j + 1])
        idx = h[part], t[part]
        v[0][idx] = (v[0][idx].float() + delta[part]).bfloat16()
    return layers


def variants(old, obj, kv, q, ids, row):
    data, wire, rec = inner(old, obj, kv, q, ids, row)
    n = ids.numel()
    g = obj.finalize.__globals__
    room = 1474560 * n // 1854 - size(wire) - 4864
    probes = g["future_queries"](obj, kv, ids)
    echoes = readbacks(obj, kv, ids)
    mask = groups(data) == 1
    table = ("local", "peak", "mix")
    if room <= 2560:
        for name in table:
            yield name, rec, size(wire)
        return
    cov = collect(rec, kv, probes) + collect(rec, kv, echoes)
    remaining = max(room - room // 8, min(room, 2560))
    block = lowrank(cov, remaining, 2.0)
    layers = apply(rec, block, 1.0)
    free = room - remaining
    peaks = torch.maximum(row["peaks"].cuda(), sample_queries(kv, echoes))
    choices = ranking(obj, kv, layers, mask, row["scores"].cuda(), peaks)
    for name, score in zip(table, choices):
        if free < 1800:
            yield name, layers, size((wire[0], block, False))
            continue
        side = sign_packet(kv, layers, score, free)
        live = sign_apply([(k, v.clone(), m) for k, v, m in layers], side)
        yield name, live, size((wire[0], block, False, side))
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
    (HERE / "results" / "sign.json").write_text(
        json.dumps(result, indent=2, allow_nan=False) + "\n"
    )


if __name__ == "__main__":
    if len(sys.argv) == 1:
        test(15)
    else:
        report(sys.argv[1])
