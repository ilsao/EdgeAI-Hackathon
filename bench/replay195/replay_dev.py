"""Estimate retrieval error with stratified source replay. Fixed dev only."""

import json
import sys
from contextlib import ExitStack
from pathlib import Path

import numpy as np
import splits
import torch
from augment import readbacks
from fd import codec, f, inner, items, load, predecessor, scores_row, size
from full import apply, collect, lowrank, projection
from panel176 import grade, labels
from probe_select import loc as prior
from real185 import score_group
from transfer_dev import loc as baseline
from transfer_dev import text_scores
from transformers import DynamicCache

HERE = Path(__file__).resolve().parent


def loc(job, i):
    d = f.WORK / "replay195" / str(job)
    d.mkdir(exist_ok=True, parents=True)
    return d / f"{i}.json"


def sample_replay(q, keys, width, size, n):
    # Stratified samples of the positions replayed from the document.
    count = min(12, size)
    idx = (
        width
        - size
        + ((2 * torch.arange(count, device=q.device) + 1) * size // (2 * count))
    )
    query = q[:, :, idx].flatten(1, 2)
    future = (query @ keys[:, n:].transpose(1, 2)).float() / 128**0.5
    causal = torch.arange(width, device=q.device)[None, :] > idx.repeat(4)[:, None]
    future.masked_fill_(causal, -torch.inf)
    return query, future.logsumexp(-1)


def replay_queries(obj, kv, ids):
    n = ids.numel()
    inst = obj.tok.encode(
        "\n\nRepeat the preceding passage exactly, starting here:\n",
        add_special_tokens=False,
    )
    suffix = obj.tok.encode(
        "<|im_end|>\n<|im_start|>assistant\n", add_special_tokens=False
    )
    parts = [[] for _ in kv]
    for start in range(0, n, 1024):
        stop = min(n, start + 1024)
        replay = torch.cat(
            (
                ids.new_tensor([inst]),
                ids[:, max(0, start - 8) : start],
                ids.new_tensor([suffix]),
                ids[:, start:stop],
            ),
            1,
        )
        cache = DynamicCache.from_legacy_cache(kv)
        with ExitStack() as stack:

            def capture(
                module, args, kw, out, *, cache=cache, replay=replay, size=stop - start
            ):
                index = module.layer_idx
                h = kw["hidden_states"]
                q = module.q_norm(module.q_proj(h).view(1, -1, 32, 128)).transpose(1, 2)
                co, si = kw["position_embeddings"]
                a, b = q.chunk(2, -1)
                q = q * co[:, None] + torch.cat((-b, a), -1) * si[:, None]
                q = q[0].reshape(8, 4, -1, 128)
                parts[index].append(
                    sample_replay(
                        q, cache.layers[index].keys[0], replay.size(1), size, n
                    )
                )

            for layer in obj.model.model.layers:
                handle = layer.self_attn.register_forward_hook(
                    capture, with_kwargs=True
                )
                stack.callback(handle.remove)
            obj.model.model(input_ids=replay, past_key_values=cache, use_cache=True)
        del capture, cache
    return [(torch.cat(q, 1), torch.cat(z, 1)) for q, z in (zip(*row) for row in parts)]


def replay_fit(rec, kv, probes):
    rows = []
    stable = []
    for (k, v, m), (key, val), (q, z) in zip(rec, kv, probes):

        def see(k1, q=q, z=z):
            l = (q @ k1[0].transpose(1, 2)).float() / 128**0.5
            return (l - torch.logaddexp(l.logsumexp(-1), z)[:, :, None]).exp()

        a = see(key)
        b = see(k)
        u, s = projection(v)
        # Correct deviations of the attention output. Center slice is shared
        # across all interior positions, leaving the protected edges unchanged.
        e = ((a.bfloat16() @ val[0]).float() - (b.bfloat16() @ v[0]).float()) / s
        p = b[:, :, 4:-4].contiguous()
        x = torch.cat([p.sum(-1, True) * 1.6, (p.bfloat16() @ u).float()], -1)
        h = torch.cat([x, e], -1)
        rows.append(h.transpose(1, 2) @ h)
        # Overlap of two attention distributions including the suffix mass.
        # Emphasize transfer from queries for which the cache still retrieves
        # much of the correct evidence.
        overlap = torch.minimum(a, b).sum(-1) + (
            1 - torch.maximum(a.sum(-1), b.sum(-1))
        )
        w = (2 * overlap - 1).clamp(0, 1)
        stable.append(h.transpose(1, 2) @ (h * w[:, :, None]))
    return torch.cat(rows), torch.cat(stable)


def variants(old, obj, kv, q, ids, row):
    _, wire, rec = inner(old, obj, kv, q, ids, row)
    n = ids.numel()
    g = obj.finalize.__globals__
    room = 1474560 * n // 1854 - size(wire) - 4864
    a = collect(rec, kv, g["future_queries"](obj, kv, ids))
    b = collect(rec, kv, readbacks(obj, kv, ids))
    c, t = replay_fit(rec, kv, replay_queries(obj, kv, ids))
    for name, cov in [
        ("sampled", a + b + c),
        ("stable", a + b + t),
        ("exchange", a + c),
    ]:
        if room <= 2560:
            yield name, rec, size(wire)
            continue
        block = lowrank(cov, room, 2.0)
        live = apply([(k, v.clone(), m) for k, v, m in rec], block, 1.0)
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
    (HERE / "results" / "replay.json").write_text(
        json.dumps(result, indent=2, allow_nan=False) + "\n"
    )


if __name__ == "__main__":
    if len(sys.argv) == 1:
        test(15)
    else:
        report(sys.argv[1])
