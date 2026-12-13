"""Post-affine INT4 residuals against the shared prediction. Fixed dev only."""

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
    d = f.WORK / "detail194" / str(job)
    d.mkdir(exist_ok=True, parents=True)
    return d / f"{i}.json"


def gather_rows(kv, idx):
    n = kv[0][0].size(2)
    cuts = np.searchsorted(idx.numpy(), np.arange(37) * (8 * n))
    pos = idx.cuda().long()
    h, t = (pos // n) % 8, pos % n
    vals = []
    for i, item in enumerate(kv):
        s = slice(cuts[i], cuts[i + 1])
        vals.append(torch.stack([x[0, h[s], t[s]] for x in item[:2]], 1))
    return torch.cat(vals).float().reshape(-1, 2, 4, 32)


def remove_details(payload):
    (shared, detail), offset = payload
    return (shared, tuple(t[:0] for t in detail)), offset


def fit_detail(x, base, mode):
    # Each group has one rounded FP16 scale. A negative scale selects the
    # residual predictor, a positive scale selects an absolute reconstruction.
    y = x.unsqueeze(3)
    predictors = {
        "absolute": torch.zeros_like(y),
        "residual": base.unsqueeze(3),
        "local": torch.stack([torch.zeros_like(base), base], 3),
    }
    r = predictors[mode]
    diff = (y - r).unsqueeze(4)
    s = diff.abs().amax(-1, True).clamp_min(2e-6) / 7
    s = s * diff.new_tensor([0.64, 0.75, 0.85, 0.93, 1.0, 1.09])[:, None]
    for _ in range(4):
        q = (diff / s).round().clamp(-7, 8)
        s = (
            (q * diff).sum(-1, True) / q.square().sum(-1, True).clamp_min(1)
        ).clamp_min(1e-7)
    s = s.half()
    q = (diff / s).round().clamp(-7, 8)
    val = (r.unsqueeze(4) + q * s).bfloat16().float()
    loss = (val - y.unsqueeze(4)).square().sum(-1).flatten(-2)
    take = loss.argmin(-1, True).unsqueeze(-1)
    scale = s.flatten(3, 4).gather(3, take).squeeze(3)
    if mode == "local":
        scale = torch.where(take.squeeze(3) >= s.size(4), -scale, scale)
    if mode == "residual":
        scale = -scale
    code = (
        q.flatten(3, 4).gather(3, take.expand(-1, -1, -1, -1, 32)).squeeze(3) + 7
    ).byte()
    return (code[..., ::2] + 16 * code[..., 1::2]).cpu(), scale.cpu()


def restore_detail(layers, detail):
    idx, code, scale = detail
    n = layers[0][0].size(2)
    cuts = np.searchsorted(idx.numpy(), np.arange(37) * (8 * n))
    pos = idx.cuda().long()
    h, t = (pos // n) % 8, pos % n
    x = code.cuda()
    scale = scale.cuda()
    q = torch.stack([x % 16, x // 16], -1).flatten(-2).float() - 7
    base = gather_rows(layers, idx)
    values = (torch.where(scale < 0, base, 0) + scale.abs() * q).flatten(-2).bfloat16()
    for i, (k, v, _) in enumerate(layers):
        s = slice(cuts[i], cuts[i + 1])
        k[0, h[s], t[s]] = values[s, 0]
        v[0, h[s], t[s]] = values[s, 1]
    return layers


def variants(old, obj, kv, q, ids, row):
    data, wire, original = inner(old, obj, kv, q, ids, row)
    n = ids.numel()
    g = obj.finalize.__globals__
    (shared, detail), offset = data
    idx = detail[0]
    x = gather_rows(kv, idx)

    def mse(y):
        return (y - x).square().mean((0, 2, 3)).tolist()

    metrics = {"original": mse(gather_rows(original, idx))}
    del original
    rec = obj.recover(remove_details(data))
    base = gather_rows(rec, idx)
    probes = g["future_queries"](obj, kv, ids)
    extra = readbacks(obj, kv, ids)
    for mode in ("absolute", "residual", "local"):
        d = (idx, *fit_detail(x, base, mode))
        wire = g["pack_exact"](obj, ((shared, d), offset), None)
        room = 1474560 * n // 1854 - size(wire) - 4864
        live = restore_detail([(k.clone(), v.clone(), m) for k, v, m in rec], d)
        metrics[mode] = mse(gather_rows(live, idx))
        block = None
        if room > 2560:
            cov = collect(live, kv, probes) + collect(live, kv, extra)
            block = lowrank(cov, room, 2.0)
            apply(live, block, 1.0)
        yield mode, live, size((wire[0], block, False)), metrics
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
        for name, layers, cost, metrics in variants(old, obj, kv, q, ids, row):
            assert cost * 1851 <= n * 1474560
            record["cost"][name] = cost
            record["distortion"] = metrics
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
    result["distortion"] = {
        mode: np.mean([r["distortion"][mode] for r in data], 0).tolist()
        for mode in data[0]["distortion"]
    }
    print(result)
    (HERE / "results" / "detail.json").write_text(
        json.dumps(result, indent=2, allow_nan=False) + "\n"
    )


if __name__ == "__main__":
    if len(sys.argv) == 1:
        test(15)
    else:
        report(sys.argv[1])
