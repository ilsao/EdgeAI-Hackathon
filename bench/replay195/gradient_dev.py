"""Tune packet offsets by distillation on the current prefix. Dev only."""

import json
import sys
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


def quiz(obj, ids):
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
    n = len(seq)

    def part(frac, count):
        start = int(n * frac)
        return seq[start : start + count]

    chunks = [
        enc("\n\nSummarize the main claims and supporting evidence in the text.")
        + tail,
        enc("\n\n請摘錄上文的一個例子並解釋其意義。") + tail,
        enc("\n\nExplain what led up to this excerpt.\n") + part(0.756, 18) + tail,
        enc("\n\nName the person, object or number associated with this passage.\n")
        + part(0.245, 18)
        + tail,
    ]
    for fs, request in [
        ([0.42, 0.72, 0.31, 0.66], "first"),
        ([0.19, 0.49, 0.81, 0.55], "last"),
    ]:
        options = []
        for letter, frac in zip("ABCD", fs):
            options += enc("\n" + letter + ". ") + part(frac, 9)
        chunks.append(
            enc("\n\nWhich quote appears " + request + "? Respond with the letter.")
            + options
            + tail
        )
    for frac in [0.063, 0.371, 0.532, 0.895]:
        excerpt = part(frac, 26)
        chunks.append(
            enc("\n\nContinue this excerpt exactly.\n")
            + excerpt[:18]
            + tail
            + excerpt[18:]
        )
    lengths = ids.new_tensor([len(c) for c in chunks])
    end = lengths.cumsum(0)
    tokens = ids.new_tensor([[t for c in chunks for t in c]])
    start = torch.repeat_interleave(end - lengths, lengths, output_size=tokens.size(1))
    idx = torch.arange(tokens.size(1), device=ids.device)
    pos = idx + n - start
    local = (start[:, None] == start[None, :]) & (idx[None, :] <= idx[:, None])
    mask = torch.nn.functional.pad(local, (n, 0), value=True)
    keep = (end[:, None] - 9 + torch.arange(9, device=ids.device)[None]).flatten()
    return tokens, pos[None], mask[None, None], keep, idx + n


def predict_probe(model, cache, qs):
    tokens, pos, mask, keep, cache_pos = qs
    h = model.model(
        input_ids=tokens,
        position_ids=pos,
        cache_position=cache_pos,
        attention_mask={"full_attention": mask},
        past_key_values=cache,
        use_cache=True,
    ).last_hidden_state[0, keep]
    return model.lm_head(h).float().log_softmax(-1)


@torch.inference_mode(False)
def gradient_layers(model, trial, qs, std, step, objective):
    # Checkpoint the inputs, then release each layer's graph during reverse traversal.
    tokens, pos, mask, keep, cache_pos = [v.clone() for v in qs]
    scale = std.clone()
    delta = step.clone()
    core = model.model

    def compute(i, h, d):
        k, v = trial[i][:2]
        cache.layers[i].keys = k
        x = v[:, :, 4:-4] + (d * scale[i]).bfloat16()[None, :, None]
        cache.layers[i].values = torch.cat((v[:, :, :4], x, v[:, :, -4:]), dim=2)
        out = core.layers[i](
            h,
            attention_mask=mask,
            position_ids=pos,
            past_key_values=cache,
            use_cache=True,
            cache_position=cache_pos,
            position_embeddings=rot,
        )
        cache.layers[i].keys = k
        cache.layers[i].values = v
        return out

    with torch.no_grad():
        cache = DynamicCache.from_legacy_cache([p[:2] for p in trial])
        h = core.embed_tokens(tokens)
        rot = core.rotary_emb(h, pos)
        states = []
        for i in range(len(trial)):
            states.append(h)
            h = compute(i, h, delta[i])
    with torch.enable_grad():
        h = h.detach().requires_grad_(True)
        y = model.lm_head(core.norm(h)[0, keep]).float().log_softmax(-1)
        loss = objective(y)
        grad = torch.autograd.grad(loss, h)[0]
        saved = loss.detach()
        del h, y, loss
        grads = torch.empty_like(delta)
        for i in range(len(states) - 1, -1, -1):
            h = states.pop().detach().requires_grad_(True)
            d = delta[i].detach().requires_grad_(True)
            out = compute(i, h, d)
            grad, dd = torch.autograd.grad(out, (h, d), grad)
            grads[i] = dd
            del out, h, d
    return grads, saved


def shift_direction(model, trial, qs, teacher, std, step):
    def obj(y):
        goal = teacher.clone()
        return (goal.exp() * (goal - y)).sum(-1).mean()

    g, loss = gradient_layers(model, trial, qs, std, step, obj)
    rms = g.square().mean(-1, True).sqrt().clamp_min(1.0e-10)
    # Damp extreme heads. A linearized loss sets the overall step length.
    u = g / (rms + rms.mean()).clamp_min(1.0e-9)
    direction = -(loss.detach().clamp_min(0) / (g * u).sum().clamp_min(1.0e-10)) * u
    return direction.nan_to_num().clamp(-0.06, 0.06), loss.detach()


def adjusted_offset(offset, shift):
    code, scale = offset
    value = code.cuda().float() * scale.cuda() + shift
    newscale = (value.abs().amax(-1, True).clamp_min(1.0e-4) / 127).half()
    newcode = (value / newscale).round().clamp(-127, 127).to(torch.int8)
    return newcode.cpu(), newscale.cpu()


def variants(old, obj, kv, q, ids, row):
    data, wire, rec = inner(old, obj, kv, q, ids, row)
    n = ids.numel()
    g = obj.finalize.__globals__
    room = 1474560 * n // 1854 - size(wire) - 4864
    cov = collect(rec, kv, g["future_queries"](obj, kv, ids)) + collect(
        rec, kv, readbacks(obj, kv, ids)
    )
    block = lowrank(cov, room, 2.0) if room > 2560 else None
    if block is None:
        for name in ("small", "single", "double"):
            yield name, rec, size(wire)
        return
    trial = apply(rec, block, 1.0)
    del cov
    qs = quiz(obj, ids)
    teacher = predict_probe(obj.model, DynamicCache.from_legacy_cache(kv), qs)
    std = torch.stack([projection(v)[1][:, 0] for _, v, _ in trial])
    zero = torch.zeros(36, 8, 128, device=std.device)
    delta, loss = shift_direction(obj.model, trial, qs, teacher, std, zero)
    nxt, loss1 = shift_direction(obj.model, trial, qs, teacher, std, delta)
    print(
        "KL",
        round(float(loss), 6),
        round(float(loss1), 6),
        round(float(delta.square().mean().sqrt()), 6),
        round(torch.cuda.max_memory_allocated() / 2**30, 2),
    )
    del trial, rec
    for name, d in [
        ("small", 0.35 * delta),
        ("single", delta),
        ("double", delta + 0.7 * nxt),
    ]:
        off = adjusted_offset(data[1], std * d)
        live = apply(obj.recover((data[0], off)), block, 1.0)
        yield name, live, size(((*wire[0][:-1], off), block, False))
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
    (HERE / "results" / "gradient.json").write_text(
        json.dumps(result, indent=2, allow_nan=False) + "\n"
    )


if __name__ == "__main__":
    if len(sys.argv) == 1:
        test(15)
    else:
        report(sys.argv[1])
