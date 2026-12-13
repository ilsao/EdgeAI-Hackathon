"""Distill on short questions synthesized using the visible context. Dev only."""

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


from gradient_dev import adjusted_offset, predict_probe, shift_direction


def branch_mask(chunks, ids):
    n = ids.numel()
    lengths = ids.new_tensor([len(c) for c in chunks])
    end = lengths.cumsum(0)
    tokens = ids.new_tensor([[t for c in chunks for t in c]])
    start = torch.repeat_interleave(end - lengths, lengths, output_size=tokens.size(1))
    idx = torch.arange(tokens.size(1), device=ids.device)
    pos = idx + n - start
    local = (start[:, None] == start[None, :]) & (idx[None, :] <= idx[:, None])
    mask = torch.nn.functional.pad(local, (n, 0), value=True)
    return tokens, pos[None], mask[None, None], end, idx + n


def parallel_suffix(model, kv, ids, chunks, count):
    # Each row has an independent position range and sees only its own generated history.
    tokens, pos, mask, end, cache_pos = branch_mask(chunks, ids)
    steps = []
    cache = DynamicCache.from_legacy_cache(kv)
    tails = end - 1
    row_ids = torch.arange(len(chunks), device=ids.device)
    keep = mask[:, :, tails, :]
    next_pos = pos[:, tails] + 1
    eye = torch.eye(len(chunks), device=ids.device, dtype=torch.bool)[None, None]
    for j in range(count):
        h = model.model(
            input_ids=tokens,
            position_ids=pos,
            cache_position=cache_pos,
            attention_mask={"full_attention": mask},
            past_key_values=cache,
            use_cache=True,
        ).last_hidden_state
        if j == 0:
            h = h[:, tails]
        tokens = model.lm_head(h).argmax(-1)
        steps.append(tokens)
        pos = next_pos + j
        cache_pos = cache_pos[-1] + 1 + row_ids
        keep = torch.cat((keep, eye), -1)
        mask = keep
    eos = model.generation_config.eos_token_id
    stops = set(eos if isinstance(eos, (list, tuple)) else [eos])
    results = []
    for row in torch.cat(steps, 0).T.tolist():
        cut = next((j for j, t in enumerate(row) if t in stops), len(row))
        results.append(row[:cut])
    return results


def generated_prompts(obj, kv, ids):
    tok = obj.tok

    def enc(t):
        return tok.encode(t, add_special_tokens=False)

    tail = enc(
        tok.apply_chat_template(
            [{"role": "user", "content": "TEXT"}],
            tokenize=False,
            add_generation_prompt=True,
            enable_thinking=False,
        ).split("TEXT")[1]
    )
    seq = ids.flatten().tolist()
    cues = [
        "the name or identifier of something mentioned there",
        "the connection between two facts",
        "a specific number, label, or date",
        "what happened before or after this part",
        "the exact wording of an important detail",
        "a cause or motivation that can be inferred",
        "a specific person, organization or location",
        "the significance of this part for the full text",
    ]
    chunks = []
    for i, cue in enumerate(cues):
        start = (2 * i + 1) * len(seq) // (2 * len(cues))
        piece = seq[start : start + 36]
        chunks.append(
            enc(
                "\n\nUsing the text above, write one short question in the language of the text about "
                + cue
                + ". Refer to this part without quoting it. Only write the question.\n"
            )
            + piece
            + tail
        )
    queries = parallel_suffix(obj.model, kv, ids, chunks, 32)
    chunks = [
        enc("\n\nAnswer briefly using the text above.\n") + q + tail for q in queries
    ]
    answers = parallel_suffix(obj.model, kv, ids, chunks, 10)
    parts = [c + a for c, a in zip(chunks, answers)]
    tokens, pos, mask, end, cache_pos = branch_mask(parts, ids)
    keep = (end[:, None] - 12 + torch.arange(12, device=ids.device)[None]).flatten()
    return tokens, pos, mask, keep, cache_pos


def read_generated(obj, kv, ids, qs):
    # Each branch has the full context and only its own causal suffix.
    tokens, pos, mask, keep, cache_pos = qs
    cache = DynamicCache.from_legacy_cache(kv)
    n = ids.numel()
    visible = mask[0, 0, keep, n:].repeat(4, 1)
    samples = []
    with ExitStack() as stack:

        def observe(m, args, kw, _out):
            h = kw["hidden_states"]
            q = m.q_norm(m.q_proj(h).view(1, -1, 32, 128)).transpose(1, 2)
            co, si = kw["position_embeddings"]
            a, b = q.chunk(2, -1)
            q = (q * co[:, None] + torch.cat((-b, a), -1) * si[:, None])[0]
            q = q[:, keep].reshape(8, -1, 128)
            k = cache.layers[m.layer_idx].keys[0, :, n:]
            z = (q @ k.transpose(1, 2)).float() / 128**0.5
            z.masked_fill_(~visible, -torch.inf)
            samples.append((q, z.logsumexp(-1)))

        for block in obj.model.model.layers:
            handle = block.self_attn.register_forward_hook(observe, with_kwargs=True)
            stack.callback(handle.remove)
        obj.model.model(
            input_ids=tokens,
            position_ids=pos,
            cache_position=cache_pos,
            attention_mask={"full_attention": mask},
            past_key_values=cache,
            use_cache=True,
        )
    return samples


def variants(old, obj, kv, q, ids, row):
    data, wire, rec = inner(old, obj, kv, q, ids, row)
    n = ids.numel()
    g = obj.finalize.__globals__
    room = 1474560 * n // 1854 - size(wire) - 4864
    cov = collect(rec, kv, g["future_queries"](obj, kv, ids)) + collect(
        rec, kv, readbacks(obj, kv, ids)
    )
    qs = generated_prompts(obj, kv, ids)
    add = collect(rec, kv, read_generated(obj, kv, ids, qs))
    if room <= 2560:
        for name in ("query", "distilled", "both"):
            yield name, rec, size(wire)
        return
    teacher = predict_probe(obj.model, DynamicCache.from_legacy_cache(kv), qs)
    for new in [False, True]:
        block = lowrank(cov + add if new else cov, room, 2.0)
        trial = apply([(k, v.clone(), m) for k, v, m in rec], block, 1.0)
        if new:
            yield "query", trial, size((wire[0], block, False))
        std = torch.stack([projection(v)[1][:, 0] for _, v, _ in trial])
        zero = torch.zeros(36, 8, 128, device=std.device)
        delta, loss = shift_direction(obj.model, trial, qs, teacher, std, zero)
        print(
            "KL",
            new,
            round(float(loss), 6),
            round(float(delta.square().mean().sqrt()), 6),
            round(torch.cuda.max_memory_allocated() / 2**30, 2),
        )
        del trial
        off = adjusted_offset(data[1], std * delta)
        live = apply(obj.recover((data[0], off)), block, 1.0)
        yield (
            ("both" if new else "distilled"),
            live,
            size(((*wire[0][:-1], off), block, False)),
        )
        del live


@torch.inference_mode()
def test(count):
    model, tok = load()
    obj = codec(model, tok)
    old = predecessor(model, tok)
    rows = splits.fixed_batch("dev")
    output = []
    for tag, ix, ids in items("delay", count):
        torch.cuda.reset_peak_memory_stats()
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
    (HERE / "results" / "synthesis.json").write_text(
        json.dumps(result, indent=2, allow_nan=False) + "\n"
    )


if __name__ == "__main__":
    if len(sys.argv) == 1:
        test(15)
    else:
        report(sys.argv[1])
