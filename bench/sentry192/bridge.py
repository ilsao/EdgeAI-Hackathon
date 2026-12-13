"""Augment the generic ridge fit with independent causal quote completion queries."""

import json
import sys
from contextlib import ExitStack

import numpy as np
import splits
import torch
from fd import codec, f, inner, items, load, predecessor, scores_row, size
from full import apply, collect, lowrank, projection
from panel176 import grade, labels
from probe_select import HERE, loc
from real185 import score_group
from transfer_dev import loc as baseline
from transfer_dev import text_scores
from transformers import DynamicCache


def challenges(obj, ids):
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
    n = ids.numel()

    def part(a, count):
        pos = int(n * a)
        return seq[pos : pos + count]

    chunks = [
        enc(
            "\n\nSummarize this material in one paragraph. Include the names of the people or things involved."
        )
        + tail,
        enc("\n\n根據前述內容提供一個具體事實，並引用相關原文。") + tail,
        enc("\n\nWhat is the significance of this passage in context?\n")
        + part(0.735, 20)
        + tail,
        enc("\n\nWhich date, quantity or identifier was mentioned near this excerpt?\n")
        + part(0.284, 17)
        + tail,
    ]
    for fractions, request in [
        ([0.59, 0.86, 0.15, 0.38], "first"),
        ([0.18, 0.74, 0.46, 0.29], "last"),
    ]:
        options = []
        for letter, frac in zip("ABCD", fractions):
            options += enc("\n" + letter + ". ") + part(frac, 12)
        chunks.append(
            enc(
                "\n\nWhich of these excerpts appears "
                + request
                + "? Answer with its letter only."
            )
            + options
            + tail
        )
    for frac in [0.325, 0.837]:
        # Cloze among four alternatives from this prefix. Ground truth is not sent to the decoder.
        snippet = part(frac, 30)
        options = []
        choices = [part(0.476, 10), snippet[-10:], part(0.91, 10), part(0.075, 10)]
        if frac > 0.5:
            choices.reverse()
        for letter, example in zip("ABCD", choices):
            options += enc("\n" + letter + ". ") + example
        chunks.append(
            enc("\n\nWhich choice follows these words? Give only the letter.\n")
            + snippet[:-10]
            + options
            + tail
        )
    for frac in [0.073, 0.257, 0.405, 0.55, 0.712, 0.882]:
        excerpt = part(frac, 34)
        chunks.append(
            enc("\n\nContinue this quote from the text, word for word.\n")
            + excerpt[:22]
            + tail
            + excerpt[22:-1]
        )
    lengths = ids.new_tensor([len(c) for c in chunks])
    end = lengths.cumsum(0)
    tokens = ids.new_tensor([[t for c in chunks for t in c]])
    start = torch.repeat_interleave(end - lengths, lengths, output_size=tokens.size(1))
    idx = torch.arange(tokens.size(1), device=ids.device)
    pos = idx + n - start
    local = (start[:, None] == start[None, :]) & (idx[None, :] <= idx[:, None])
    mask = torch.nn.functional.pad(local, (n, 0), value=True)
    keep = torch.cat(
        [
            (end[:8, None] - 8 + torch.arange(8, device=ids.device)[None]).flatten(),
            (end[8:, None] - 12 + torch.arange(12, device=ids.device)[None]).flatten(),
        ]
    )
    return tokens, pos[None], mask[None, None], keep, idx + n


def bridge(obj, kv, rec, ids):
    tokens, pos, mask, keep, cache_pos = challenges(obj, ids)
    n = ids.numel()
    visible = mask[0, 0, keep, n:].repeat(4, 1)
    teacher = []
    fixed = []
    shifted = []

    def run(parts, first):
        cache = DynamicCache.from_legacy_cache([p[:2] for p in parts])
        with ExitStack() as stack:

            def observe(m, args, kw, _out):
                i = m.layer_idx
                h = kw["hidden_states"]
                q = m.q_norm(m.q_proj(h).view(1, -1, 32, 128)).transpose(1, 2)
                co, si = kw["position_embeddings"]
                a, b = q.chunk(2, -1)
                q = (q * co[:, None] + torch.cat((-b, a), -1) * si[:, None])[0]
                q = q[:, keep].reshape(8, -1, 128)
                entry = cache.layers[i]
                key = entry.keys[0, :, n:]
                value = entry.values[0, :, n:]
                logits = (q @ key.transpose(1, 2)).float() / 128**0.5
                logits.masked_fill_(~visible, -torch.inf)
                z = logits.logsumexp(-1)
                suffix = (logits.softmax(-1).bfloat16() @ value).float()

                def output(k, v):
                    score = (q @ k[0].transpose(1, 2)).float() / 128**0.5
                    logsum = score.logsumexp(-1)
                    p = (score - torch.logaddexp(logsum, z)[:, :, None]).exp()
                    result = (p.bfloat16() @ v[0]).float() + (z - logsum).sigmoid()[
                        :, :, None
                    ] * suffix
                    return result, p[:, :, 4:-4].contiguous()

                if first:
                    teacher.append(output(*kv[i][:2])[0])
                k, v, _ = rec[i]
                trial, p = output(k, v)
                u, s = projection(v)
                e = (teacher[i] - trial) / s
                x = torch.cat([1.6 * p.sum(-1, True), (p.bfloat16() @ u).float()], -1)
                h = torch.cat([x, e], -1)
                (fixed if first else shifted).append(h.transpose(1, 2) @ h)

            for block in obj.model.model.layers:
                hook = block.self_attn.register_forward_hook(observe, with_kwargs=True)
                stack.callback(hook.remove)
            obj.model.model(
                input_ids=tokens,
                position_ids=pos,
                cache_position=cache_pos,
                attention_mask={"full_attention": mask},
                past_key_values=cache,
                use_cache=True,
            )

    run(kv, True)
    run(rec, False)
    return torch.cat(fixed), torch.cat(shifted)


def variants(old, obj, kv, q, ids, row):
    _, wire, rec = inner(old, obj, kv, q, ids, row)
    n = ids.numel()
    probes = obj.finalize.__globals__["future_queries"](obj, kv, ids)
    primary = collect(rec, kv, probes)
    fixed, shifted = bridge(obj, kv, rec, ids)
    free = int(n * 147456 / 185.4) - size(wire) - 4864

    def alter(cov, alpha):
        if free <= 2560:
            return rec, size(wire)
        block = lowrank(cov, free, 2.0)
        out = apply([(k, v.clone(), m) for k, v, m in rec], block, alpha)
        return out, size((wire[0], block, False))

    for name, cov, alpha in [
        ("paired", primary + fixed, 1.0),
        ("student", primary + shifted, 1.0),
        ("damped", primary + 0.5 * shifted + 0.5 * fixed, 0.65),
    ]:
        out, b = alter(cov, alpha)
        yield name, out, b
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
    for r, y in zip(data, ref, strict=True):
        fields = ("tag", "ix", "n") + (("id",) if r["tag"] == "delayed" else ())
        assert all(r[k] == y[k] for k in fields)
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
    (HERE / "results" / "bridge.json").write_text(
        json.dumps(result, indent=2, allow_nan=False) + "\n"
    )


if __name__ == "__main__":
    if len(sys.argv) == 1:
        test(15)
    else:
        report(sys.argv[1])
