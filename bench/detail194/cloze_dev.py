"""Post-affine INT4 residuals against the shared prediction. Fixed dev only."""

import json
import sys
from contextlib import ExitStack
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
from transformers import DynamicCache

HERE = Path(__file__).resolve().parent


def loc(job, i):
    d = f.WORK / "detail194" / str(job)
    d.mkdir(exist_ok=True, parents=True)
    return d / f"{i}.json"


def hidden_spans(obj, ids):
    tok = obj.tok

    def enc(t):
        return tok.encode(t, add_special_tokens=False)

    template = enc(
        tok.apply_chat_template(
            [{"role": "user", "content": "SOURCE"}],
            tokenize=False,
            add_generation_prompt=True,
            enable_thinking=False,
        ).split("SOURCE")[1]
    )
    n = ids.numel()
    seq = ids.flatten().tolist()
    chunks = []
    widths = []
    for j in range(12):
        # Complement the readback probes. No questions or labels are given.
        p = int((j + 0.5) / 12 * n)
        left = seq[p - 15 : p]
        answer = seq[p : p + 9]
        right = seq[p + 9 : p + 22]
        if j % 3 == 0:
            prompt = (
                enc(
                    "\n\nIn the passage, what immediately precedes this phrase? Return only the preceding text.\n"
                )
                + right
            )
        elif j % 3 == 1:
            prompt = (
                enc(
                    "\n\nRecover the missing words in the quoted sentence from the preceding text. Return only the missing part.\n"
                )
                + left
                + enc(" [MASK] ")
                + right
            )
        else:
            prompt = (
                enc("\n\n請從上文找出省略的內容，僅輸出缺漏的原文。\n")
                + left
                + enc(" …… ")
                + right
            )
        chunk = prompt + template + answer[:-1]
        chunks.append(chunk)
        widths.append(len(chunk))
    tokens = ids.new_tensor([[v for chunk in chunks for v in chunk]])
    lens = ids.new_tensor(widths)
    end = lens.cumsum(0)
    start = torch.repeat_interleave(end - lens, lens, output_size=tokens.size(1))
    index = torch.arange(tokens.size(1), device=ids.device)
    ok = (start[None, :] == start[:, None]) & (index[None, :] <= index[:, None])
    mask = torch.nn.functional.pad(ok, (n, 0), value=True)
    keep = (end[:, None] - 9 + torch.arange(9, device=ids.device)[None]).flatten()
    return tokens, (index - start + n)[None], mask[None, None], keep, index + n


def cloze(obj, kv, ids):
    # Each branch has the full context and only its own causal suffix.
    tokens, pos, mask, keep, cache_pos = hidden_spans(obj, ids)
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
    _, wire, rec = inner(old, obj, kv, q, ids, row)
    n = ids.numel()
    g = obj.finalize.__globals__
    room = 1474560 * n // 1854 - size(wire) - 4864
    a = collect(rec, kv, g["future_queries"](obj, kv, ids))
    b = collect(rec, kv, readbacks(obj, kv, ids))
    c = collect(rec, kv, cloze(obj, kv, ids))
    for name, cov in [
        ("span", a + c),
        ("union", a + b + c),
        ("fixed", a + 0.5 * (b + c)),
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
    (HERE / "results" / "cloze.json").write_text(
        json.dumps(result, indent=2, allow_nan=False) + "\n"
    )


if __name__ == "__main__":
    if len(sys.argv) == 1:
        test(15)
    else:
        report(sys.argv[1])
