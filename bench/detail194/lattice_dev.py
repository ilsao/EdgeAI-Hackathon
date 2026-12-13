"""Post-affine INT4 residuals against the shared prediction. Fixed dev only."""

import json
import sys
from pathlib import Path

import numpy as np
import splits
import torch
from augment import readbacks
from fd import codec, f, items, load, predecessor, scores_row, size
from full import apply, collect, lowrank
from panel176 import grade, labels
from probe_select import loc as prior
from real185 import score_group
from transfer_dev import loc as baseline
from transfer_dev import text_scores

HERE = Path(__file__).resolve().parent


def loc(job, i):
    d = f.WORK / "detail194" / str(job)
    d.mkdir(exist_ok=True, parents=True)
    return d / f"{i}.json"


rotary = None


def projected(obj, side):
    code, scale = side
    code = code.cuda()
    scale = scale.cuda()[:, :, None]
    # The scale sign selects the origin of this 16-level lattice.
    z = torch.stack([code % 16, code // 16], -1).view(*scale.shape[:2], 64)
    z = (z.float() - 7 - 0.5 * (scale < 0)) * scale.abs()
    return (z.flatten(1) * obj.params["sigma"]).bfloat16()


def predicted(obj, side):
    y = projected(obj, side)
    n = y.size(0)
    pos = torch.arange(n, device="cuda")
    for i in range(36):
        z = (y @ obj.params["map"][i].T).view(n, 16, 128).transpose(0, 1)
        x = (z.float() * obj.params["rms"][i, :, None]) @ obj.params["inverse"][
            i
        ].float()
        yield rotary(x[:8], pos), x[8:]


def shared(obj, side):
    y = projected(obj, side)
    for i in range(36):
        z = (y @ obj.params["map"][i].T).view(y.size(0), 16, 128).transpose(0, 1)
        yield (z.float() * obj.params["rms"][i, :, None]) @ obj.params["inverse"][
            i
        ].float()


def lattice(z, sigma, shift, power):
    y = z.view(len(z), 4, 1, 64)
    weight = sigma.float().abs().clamp_min(1e-6).reshape(1, 4, 1, 64) ** power
    weight = weight / weight.mean(-1, True)
    cands = y.new_tensor([0.70, 0.82, 0.91, 1.0, 1.07])
    count = 2 if shift else 1
    offsets = y.new_tensor([7.0, 7.5][:count]).repeat_interleave(5)[None, None, :, None]
    steps = (
        y.abs().amax(-1, True).clamp_min(1e-7)
        * cands.repeat(count)[None, None, :, None]
        / 7
    )
    for _ in range(4):
        quant = (y / steps + offsets).round().clamp(0, 15) - offsets
        steps = (
            (quant * weight * y).sum(-1, True)
            / (quant.square() * weight).sum(-1, True).clamp_min(1e-8)
        ).clamp_min(1e-7)
    steps = steps.half()
    code = (y / steps + offsets).round().clamp(0, 15)
    diff = (code - offsets) * steps - y
    idx = (weight * diff.square()).sum(-1).argmin(-1, True)
    scale = steps.squeeze(-1).gather(-1, idx)
    scale = torch.where(idx >= 5, -scale, scale).squeeze(-1)
    code = code.gather(2, idx.unsqueeze(-1).expand(-1, -1, -1, 64)).flatten(1).byte()
    return (code[:, ::2] + 16 * code[:, 1::2]).cpu(), scale.cpu()


def variants(old, obj, kv, q, ids, row):
    global rotary
    data = old.inner_packet(row["packet"])
    g = obj.finalize.__globals__
    rotary = g["rotary"]
    g.update(predicted=predicted, shared=shared)
    n = ids.numel()
    side = g["encode"](obj, kv)
    payload = g["replace"](data, side)
    delta = g["directions"](obj, kv, obj.recover(payload), row["scores"].cuda())
    z = g["normalized"](obj, side) + 0.35 * delta
    proto = g["lloyd"](z)
    assert all(torch.equal(x, y) for x, y in zip(proto, data[0][0][1]))
    probes = g["future_queries"](obj, kv, ids)
    extra = readbacks(obj, kv, ids)
    for name, shift, power in [
        ("stagger", True, 0),
        ("weighted", False, 1),
        ("both", True, 1),
    ]:
        variant = lattice(z, obj.params["sigma"], shift, power)
        fresh = g["replace"](data, variant)
        wire = g["pack_exact"](obj, fresh, None)
        room = 1474560 * n // 1854 - size(wire) - 4864
        live = obj.recover(fresh)
        block = None
        if room > 2560:
            cov = collect(live, kv, probes) + collect(live, kv, extra)
            block = lowrank(cov, room, 2.0)
            apply(live, block, 1.0)
        yield name, live, size((wire[0], block, False))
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
    (HERE / "results" / "lattice.json").write_text(
        json.dumps(result, indent=2, allow_nan=False) + "\n"
    )


if __name__ == "__main__":
    if len(sys.argv) == 1:
        test(15)
    else:
        report(sys.argv[1])
