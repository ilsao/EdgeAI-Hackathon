"""Per-token precision and attention temperature. Fit only on synthetic queries."""

import json
import sys
import zlib

import numpy as np
import splits
import torch
from augment import readbacks
from fd import codec, f, inner, items, load, predecessor, scores_row, size
from full import apply, collect, lowrank
from panel176 import grade, labels
from probe_select import loc as prior
from rank_dev import HERE, loc
from real185 import score_group
from transfer_dev import loc as baseline
from transfer_dev import text_scores


def groups(inner):
    (fields, _), detail = inner[0]
    bits = np.frombuffer(zlib.decompress(fields[3].numpy()), dtype=np.uint8)
    mask = torch.from_numpy(np.unpackbits(bits)).cuda().reshape(36, 8, -1)
    mask.view(-1)[detail[0].cuda().long()] = 2
    mask[:, :, :4] = 2
    mask[:, :, -4:] = 2
    return mask


def thermal_fit(kv, rec, mask, probes):
    # Newton step for the cross entropy of teacher and student attentions.
    grads = []
    hess = []
    for (key, _), (kh, _, _), group, (q, z) in zip(kv, rec, mask, probes):
        selector = torch.nn.functional.one_hot(group.long(), 3).float()
        selector[:, :4] = 0
        selector[:, -4:] = 0
        grad = selector.new_zeros(8, 3)
        h = selector.new_zeros(8, 3, 3)
        for start in range(0, q.size(1), 192):
            query = q[:, start : start + 192]
            loc = z[:, start : start + 192]

            def prob(k, query=query, loc=loc):
                l = (query @ k[0].transpose(1, 2)).float() / 128**0.5
                p = (l - torch.logaddexp(l.logsumexp(-1), loc)[:, :, None]).exp()
                return l, p

            _, a = prob(key)
            l, b = prob(kh)
            grad += (((a - b) * l).sum(1)[:, None] @ selector).squeeze(1)
            prod = b * l
            mean = prod @ selector
            var = ((prod * l).sum(1)[:, None] @ selector).squeeze(1)
            h += torch.diag_embed(var) - mean.transpose(1, 2) @ mean
            del a, b, l, prod, _
        grads.append(grad)
        hess.append(h)
    return torch.cat(grads), torch.cat(hess)


def temperatures(grad, h):
    base = h.diagonal(dim1=-1, dim2=-2).mean(-1).clamp_min(0)
    reg = 2 + 0.20 * base
    eye = torch.eye(3, device=h.device)
    separate = torch.linalg.solve_ex(h + eye * reg[:, None, None], grad[:, :, None])[
        0
    ].squeeze(-1)
    together = grad.sum(1) / (h.sum((1, 2)).clamp_min(0) + 3 * reg)
    for name, delta in [
        ("global", together[:, None].expand(-1, 3)),
        ("groups", separate),
        ("half", 0.5 * separate),
    ]:
        yield (
            name,
            (1 + delta.clamp(-0.055, 0.055)).half().view(36, 8, 3).contiguous().cpu(),
        )


def rescale_k(layers, mask, scales):
    for (k, _, _), parts, gain in zip(layers, mask, scales.cuda()):
        amp = gain.gather(1, parts[:, 4:-4].long())
        k[0, :, 4:-4] = (k[0, :, 4:-4].float() * amp[:, :, None]).bfloat16()
    return layers


def variants(old, obj, kv, q, ids, row):
    data, wire, rec = inner(old, obj, kv, q, ids, row)
    n = ids.numel()
    mask = groups(data)
    probes = obj.finalize.__globals__["future_queries"](obj, kv, ids)
    extra = readbacks(obj, kv, ids)
    x, y = thermal_fit(kv, rec, mask, probes)
    u, v = thermal_fit(kv, rec, mask, extra)
    room = int(n * 147456 / 185.4) - size(wire) - 4864
    for name, amp in temperatures(x + u, y + v):
        if room <= 2560:
            yield name, rec, size(wire)
            continue
        copy = rescale_k([(k.clone(), v.clone(), m) for k, v, m in rec], mask, amp)
        cov = collect(copy, kv, probes) + collect(copy, kv, extra)
        block = lowrank(cov, room, 2.0)
        out = apply(copy, block, 1.0)
        yield name, out, size((wire[0], (amp, block), False))
        del out, copy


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
    (HERE / "results" / "thermal.json").write_text(
        json.dumps(result, indent=2, allow_nan=False) + "\n"
    )


if __name__ == "__main__":
    if len(sys.argv) == 1:
        test(15)
    else:
        report(sys.argv[1])
