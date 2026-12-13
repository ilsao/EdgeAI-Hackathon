"""Dev only. Test literal-answer stability under fidelity-aware V compensation."""

import json
import sys
from pathlib import Path

import numpy as np
import splits
import torch
from fd import codec, f, inner, items, load, predecessor, scores_row, size
from full import lowrank, projection
from panel176 import grade, labels
from probe185 import groups
from real185 import score_group

HERE = Path(__file__).resolve().parent
CACHE = f.WORK / "guard191"


def loc(run, sh):
    d = CACHE / str(run)
    d.mkdir(exist_ok=True, parents=True)
    return d / f"{sh}.json"


def collect(rec, kv, probes, gate):
    rows = []
    for (k, v, _), (key, val), (q, z), weight in zip(rec, kv, probes, gate):

        def see(k1, q=q, z=z):
            l = (q @ k1[0].transpose(1, 2)).float() / 128**0.5
            return (l - torch.logaddexp(l.logsumexp(-1), z)[:, :, None]).exp()

        a = see(key)
        b = see(k)
        u, s = projection(v)
        # Correct deviations of the attention output. Center slice is shared
        # across all interior positions, leaving the protected edges unchanged.
        e = ((a.bfloat16() @ val[0]).float() - (b.bfloat16() @ v[0]).float()) / s
        p = b[:, :, 4:-4] * weight[:, None, 4:-4]
        x = torch.cat([p.sum(-1, True) * 1.6, (p.bfloat16() @ u).float()], -1)
        h = torch.cat([x, e], -1)
        rows.append(h.transpose(1, 2) @ h)
    return torch.cat(rows)


def apply(layers, block, factor, gate):
    h, off, (code, s) = block
    if not len(h):
        return layers
    # Dense application via 288 independent matrices
    z = code.cuda()
    xy = (torch.stack([z % 16, z // 16], -1).flatten(-2).float() - 7) * s.cuda()
    left = torch.cat([off.cuda().float() * 1.6, xy[:, 0]], 1)
    # A head may own several rank-one terms. Accumulate in stream order:
    # parallel atomic additions can differ by an ulp before BF16 rounding.
    pos = torch.arange(289, device=z.device)
    bounds = torch.searchsorted(h.cuda().long(), pos)
    w = z.new_zeros(288, 129, 128, dtype=torch.float32)
    packed = torch.nn.functional.pad(torch.cat([left, xy[:, 1]], 1), (0, 0, 0, 1))
    for j in range(8):
        row = bounds[:-1] + j
        piece = packed[torch.where(row < bounds[1:], row, len(h))]
        w += piece[:, :129, None] * piece[:, None, 129:]
    w = (w * factor).reshape(36, 8, 129, 128)
    for i, (_, v, _) in enumerate(layers):
        raw, std = projection(v)
        step = (raw @ w[i, :, 1:].bfloat16()).float() + w[i, :, :1]
        v[0, :, 4:-4] = (
            v[0, :, 4:-4].float() + step.clamp(-0.6, 0.6) * std * gate[i, :, 4:-4, None]
        ).bfloat16()
    return layers


def variants(old, obj, kv, q, ids, row):
    data, wire, rec = inner(old, obj, kv, q, ids, row)
    n = ids.numel()
    yield "exact", rec, size(wire)
    mask = groups(data)
    probe = obj.finalize.__globals__["future_queries"](obj, kv, ids)
    free = int(n * 147456 / 185.4) - size(wire) - 4864
    for name, levels, alpha in [
        ("wide", [1.0, 1.0, 1.0], 1.0),
        ("predict", [1.0, 0.25, 0.0], 1.0),
        ("landmark", [0.0, 1.0, 0.0], 0.75),
        ("interior", [1.0, 1.0, 0.0], 0.65),
    ]:
        gate = mask.new_tensor(levels, dtype=torch.float32)[mask.long()]
        cov = collect(rec, kv, probe, gate)
        if free <= 2560:
            yield name, rec, size(wire)
            continue
        block = lowrank(cov, free, 2.0)
        out = apply([(k, v.clone(), m) for k, v, m in rec], block, alpha, gate)
        yield name, out, size((wire[0], block, False))
        del out


def text_scores(spec, refs, ans):
    def normal(x):
        return " ".join(x.casefold().split())

    keys = [normal(a) for a in refs if isinstance(a, str) and normal(a)]
    clean = normal(ans)
    return [
        float(f.score(spec, ans)),
        float(any(a in clean for a in keys)),
        float(clean in keys),
    ]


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
        if tag != "race":
            record["metrics"]["bf16"] = score_group(model, tok, tag, ids, s, limit, kv)
        else:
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
        result["arms"][name] = tab
    print(result)
    (HERE / "results" / "development.json").write_text(
        json.dumps(result, indent=2, allow_nan=False) + "\n"
    )


if __name__ == "__main__":
    if len(sys.argv) == 1:
        test(15)
    else:
        report(sys.argv[1])
