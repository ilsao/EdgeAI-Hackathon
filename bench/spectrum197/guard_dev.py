"""Probe-constrained value residual coding with delayed questions."""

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


from tempfile import TemporaryDirectory

from copy_ans import copied
from credit_dev import reserve
from shared185 import OLD
from sign_dev import sign_apply, sign_packet
from thermal_dev import groups


def exposure(kv, layers, probes, echoes):
    # Predict loss improvement for a V correction in its quantized direction.
    # Match teacher and student prefix mass, keeping the suffix in the partition.
    rows = []
    for (teacher, v), (k, y, _), first, second in zip(kv, layers, probes, echoes):
        delta = v[0].float() - y[0].float()
        amp = delta.abs().mean(2, True)
        code = torch.where(delta > 0, amp, -amp)
        energy = code.square().sum(2).clamp_min(1.0e-10)
        scores = []
        for q, z in (first, second):

            def weights(key, q=q, z=z):
                log = (q @ key[0].transpose(1, 2)).float() / 128**0.5
                return (log - torch.logaddexp(log.logsumexp(-1), z)[:, :, None]).exp()

            p = weights(teacher)
            t = weights(k)
            err = (p.bfloat16() @ v[0]).float() - (t.bfloat16() @ y[0]).float()
            projected = (t.transpose(1, 2).bfloat16() @ err.bfloat16()).float()
            dot = (projected * code).sum(2) / energy
            h = t.square().sum(1)
            scores.extend([dot, h])
            del t, p, projected
        energy = (
            amp.squeeze(-1) * 128**0.5 / v[0].float().norm(dim=-1).clamp_min(1.0e-6)
        )
        rows.append(torch.stack([energy.clamp_max(2), *scores]))
    return torch.stack(rows, 1)


def guard_packets(obj, kv, layers, data, local, probes, echoes, free):
    amp, u, h, w, z = exposure(kv, layers, probes, echoes)
    importance = obj.select(local, 0.5).clamp_min(0) * amp
    keep = groups(data) == 1
    base = importance.masked_fill(~keep, 0.0)
    # If the error derivative has opposite sign, do not spend bits on that row.
    # The capped step cannot overshoot the scalar optimum for the joint loss.
    gain = (u + w) / (h + z).clamp_min(1.0e-12)
    joint = gain.clamp(0, 1)
    strict = ((u >= 0.5 * h) & (w >= 0.5 * z) & (h + z > 1.0e-12)).float()
    # Give each probe family one veto if the update moves in the wrong direction.
    agree = joint * ((u >= 0) & (w >= 0))
    for name, step in [("joint", joint), ("agree", agree), ("strict", strict)]:
        score = base * (step * (2 - step)).clamp_min(0).sqrt()
        ix, scale, packed = sign_packet(kv, layers, score, free)
        factor = step.flatten()[ix.cuda().long()].cpu()
        use = factor > 0.05
        side = ix[use], (scale[use].float() * factor[use, None]).half(), packed[use]
        yield name, side


def variants(old, obj, kv, q, ids, row):
    data, wire, rec = inner(old, obj, kv, q, ids, row)
    n = ids.numel()
    g = obj.finalize.__globals__
    room = 1474560 * n // 1854 - size(wire) - 4864
    packed = g["compact_wire"](obj, wire[0], data)
    free = reserve(wire[0], packed)
    names = ("joint", "agree", "strict")
    if room <= 2560:
        for name in names:
            yield name, rec, size((packed, None, False))
        return
    probes = g["future_queries"](obj, kv, ids)
    echoes = readbacks(obj, kv, ids)
    cov = collect(rec, kv, probes) + collect(rec, kv, echoes)
    block = lowrank(cov, room, 2.0)
    layers = apply(rec, block, 1.0)
    heads, off, (code, s) = block
    block = heads, off, (g["best_compress"](code) if code.numel() else (False, code), s)
    if free < 1800:
        for name in names:
            yield name, layers, size((packed, block, False))
        return
    for name, side in guard_packets(
        obj, kv, layers, data, row["scores"].cuda(), probes, echoes, free
    ):
        live = sign_apply([(k, v.clone(), m) for k, v, m in layers], side)
        yield name, live, size((packed, block, False, side))
        del live


@torch.inference_mode()
def test(count):
    model, tok = load()
    src = OLD.parent / "replay195/compress.py"
    with TemporaryDirectory() as d:
        path = Path(d) / "compress.py"
        path.write_text(copied(src.read_text()))
        path.with_name("assets.pt").symlink_to(src.with_name("assets.pt"))
        obj = f.codec(path, 1, model, tok)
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
    (HERE / "results" / "guard.json").write_text(
        json.dumps(result, indent=2, allow_nan=False) + "\n"
    )


if __name__ == "__main__":
    if len(sys.argv) == 1:
        test(15)
    else:
        report(sys.argv[1])
