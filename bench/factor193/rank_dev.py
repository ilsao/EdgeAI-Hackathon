"""Assess precision vs number of low-rank updates on the fixed dev panel only."""

import json
import sys
from pathlib import Path

import numpy as np
import splits
import torch
from augment import readbacks
from fd import codec, f, inner, items, load, predecessor, scores_row, size
from full import collect, mode, normal, projection
from panel176 import grade, labels
from probe_select import loc as prior
from real185 import score_group
from transfer_dev import loc as baseline
from transfer_dev import text_scores

HERE = Path(__file__).resolve().parent


def loc(job, i):
    d = f.WORK / "factor193" / str(job)
    d.mkdir(parents=True, exist_ok=True)
    return d / f"{i}.json"


def pack_directions(indices, bits):
    # Planar, high to low bit; lossless representation of the quantized coefficients.
    groups = indices.reshape(len(indices), 2, 16, 8)
    bit = torch.arange(bits, device=indices.device)
    pos = torch.arange(8, device=indices.device)
    stream = ((groups.unsqueeze(-1) >> bit) & 1) << pos[:, None]
    return stream.sum(-2).byte().contiguous().cpu()


def unpack_directions(stream, bits):
    codes = stream.cuda()
    bit = torch.arange(bits, device=codes.device)
    pos = torch.arange(8, device=codes.device)
    return (((codes.unsqueeze(-2) >> pos[:, None]) & 1) << bit).sum(-1).flatten(-2)


def grid(x, bits):
    # Squared-error search over symmetric (3-bit) or mid-rise (2-bit) grids.
    bound = 3.0 if bits == 3 else 1.5
    multipliers = x.new_tensor([0.38, 0.55, 0.72, 0.86, 1.0, 1.2])
    start = x.abs().amax(-1, True).clamp_min(1e-6) / bound
    s = start[..., None] * multipliers[:, None]
    y = x[..., None, :]
    for _ in range(3):
        q = (y / s + bound).round().clamp(0, bound * 2) - bound
        s = ((q * y).sum(-1, True) / q.square().sum(-1, True).clamp_min(1)).clamp_min(
            1e-7
        )
    s = s.half().float()
    q = (y / s + bound).round().clamp(0, bound * 2)
    loss = ((q - bound) * s - y).square().sum(-1)
    take = loss.argmin(-1, True)
    scale = s.squeeze(-1).gather(-1, take)
    idx = (x / scale + bound).round().clamp(0, bound * 2)
    return idx.byte(), scale.half(), (idx - bound) * scale


def factor_fit(cov, room, bits, refit):
    # Leave a small portion of the old space unused to cover the entropy savings
    # of the 4-bit representation. No data from the task is used here.
    take = max(0, int((room - 2304) * 0.82) // (32 * bits + 8))
    m = min(12, max(2, (2 * take + 287) // 288))
    sol, c = normal(cov, 2.0)
    xy = cov[:, :129, 129:]
    xx = cov[:, :129, :129]
    reg = 2 * (xx.diagonal(dim1=1, dim2=2).sum(1) / 128 + 1)[:, None, None]
    h = xx + reg * torch.eye(129, device=xx.device)
    gains = []
    chunks = []
    for _ in range(m):
        x, g, c = mode(sol, c)
        vec = x[:, 129:]
        uc, us, u = grid(vec, bits)
        a = x[:, :129]
        if refit:
            a = (sol @ u[:, :, None]).squeeze(2) / u.square().sum(-1, True).clamp_min(
                1e-6
            )
        ac, ass, aq = grid(a[:, 1:], bits)
        off = a[:, :1]
        if refit:
            w = u.square().sum(-1, True).clamp_min(1e-6)
            off = (
                ((xy[:, 0] * u).sum(-1, True) / w) - (h[:, 0, 1:] * aq).sum(-1, True)
            ) / h[:, 0, :1]
            z = torch.cat([off, aq], 1)[:, :, None]
            hz = h @ z
            out = z.transpose(1, 2) @ xy
            g = (2 * (out * u[:, None]).sum(-1) - w * (z * hz).sum(1)).flatten()
            # Remove the actual quantized term in the regularized least squares metric.
            sol = sol - z * u[:, None]
            xy = xy - hz * u[:, None]
            c = xy.transpose(1, 2) @ sol
        gains.append(g)
        chunks.append((off.half(), torch.stack([ac, uc], 1), torch.stack([ass, us], 1)))
    weight = torch.stack(gains, 1)
    energy = cov[:, 129:, 129:].diagonal(dim1=1, dim2=2).sum(1, True)
    scores = weight / (1 + energy).sqrt()
    idx = (
        scores.flatten()
        .topk(min(take, scores.numel()), sorted=False)
        .indices.sort()
        .values
    )
    off, code, scale = [torch.stack(t, 1).flatten(0, 1)[idx] for t in zip(*chunks)]
    return (
        (idx // m).short().cpu(),
        off.cpu(),
        (pack_directions(code, bits), scale.cpu()),
    )


def use_factors(layers, block):
    h, off, (code, s) = block
    if not len(h):
        return layers
    # Dense application via 288 independent matrices
    z = code.cuda()
    bits = z.size(-1)
    xy = (unpack_directions(code, bits).float() - (3 if bits == 3 else 1.5)) * s.cuda()
    left = torch.cat([off.cuda().float() * 1.6, xy[:, 0]], 1)
    # A head may own several rank-one terms. Accumulate in stream order:
    # parallel atomic additions can differ by an ulp before BF16 rounding.
    pos = torch.arange(289, device=z.device)
    bounds = torch.searchsorted(h.cuda().long(), pos)
    w = z.new_zeros(288, 129, 128, dtype=torch.float32)
    packed = torch.nn.functional.pad(torch.cat([left, xy[:, 1]], 1), (0, 0, 0, 1))
    for j in range(12):
        row = bounds[:-1] + j
        piece = packed[torch.where(row < bounds[1:], row, len(h))]
        w += piece[:, :129, None] * piece[:, None, 129:]
    w = w.reshape(36, 8, 129, 128)
    for i, (_, v, _) in enumerate(layers):
        raw, std = projection(v)
        step = (raw @ w[i, :, 1:].bfloat16()).float() + w[i, :, :1]
        v[0, :, 4:-4] = (v[0, :, 4:-4].float() + step.clamp(-0.6, 0.6) * std).bfloat16()
    return layers


def variants(old, obj, kv, q, ids, row):
    _, wire, rec = inner(old, obj, kv, q, ids, row)
    n = ids.numel()
    probes = obj.finalize.__globals__["future_queries"](obj, kv, ids)
    cov = collect(rec, kv, probes) + collect(rec, kv, readbacks(obj, kv, ids))
    room = int(n * 147456 / 185.4) - size(wire) - 4864
    for name, bits, refit in [
        ("three", 3, False),
        ("refit3", 3, True),
        ("refit2", 2, True),
    ]:
        if room <= 2560:
            yield name, rec, size(wire)
            continue
        block = factor_fit(cov, room, bits, refit)
        out = use_factors([(k, v.clone(), m) for k, v, m in rec], block)
        yield name, out, size((wire[0], block, False))
        del out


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
    (HERE / "results" / "rank.json").write_text(
        json.dumps(result, indent=2, allow_nan=False) + "\n"
    )


if __name__ == "__main__":
    if len(sys.argv) == 1:
        test(15)
    else:
        report(sys.argv[1])
