"""Measure frozen binary decisions against different suffixes. Calibration articles only."""

import json
import sys
from pathlib import Path

import torch
from bridge import challenges
from fd import f, load
from mc import logits
from shared185 import OLD
from training import examples
from transformers import DynamicCache

HERE = Path(__file__).resolve().parent


def loc(job, i):
    d = f.WORK / "tangent199" / str(job)
    d.mkdir(exist_ok=True, parents=True)
    return d / f"{i}.json"


def panel(obj, ids):
    tokens, pos, mask, keep, cp = challenges(obj, ids)
    # Four independent choice and cloze queries generated from the current prefix.
    ends = keep[:64].reshape(8, 8)[:, -1]
    left = int(ends[3]) + 1
    right = int(ends[7]) + 1
    n = ids.numel()
    length = right - left
    t = tokens[:, left:right]
    m = mask[:, :, left:right, n + left : n + right]
    return (
        t,
        pos[:, left:right],
        torch.nn.functional.pad(m, (n, 0), value=True),
        ends[4:] - left,
        cp[:length],
    )


def predict(model, layers, batch):
    t, pos, mask, keep, cp = batch
    h = model.model(
        input_ids=t,
        past_key_values=DynamicCache.from_legacy_cache([p[:2] for p in layers]),
        position_ids=pos,
        cache_position=cp,
        attention_mask={"full_attention": mask},
        use_cache=True,
    ).last_hidden_state
    return model.lm_head(h[0, keep]).float().log_softmax(-1)


@torch.inference_mode(False)
def switch_gradient(model, trial, predicted, qs, step, teacher):
    # Checkpoint the inputs, then release each layer's graph during reverse traversal.
    tokens, pos, mask, keep, cache_pos = [v.clone() for v in qs]
    goal = teacher.clone()
    delta = step.clone()
    core = model.model

    def compute(i, h, d):
        k, v = trial[i][:2]
        a, b = predicted[i][:2]
        change = d[None, :, None, None]
        # Compute central differences in the field coordinates at original precision.
        cache.layers[i].keys = (k.float() + change * (a.float() - k.float())).bfloat16()
        cache.layers[i].values = (
            v.float() + change * (b.float() - v.float())
        ).bfloat16()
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
    # Recompute only for differentiation with a deterministic attention kernel.
    # Store the states produced by the same backend as regular forward passes.
    with (
        torch.enable_grad(),
        torch.nn.attention.sdpa_kernel(torch.nn.attention.SDPBackend.MATH),
    ):
        h = h.detach().requires_grad_(True)
        y = model.lm_head(core.norm(h)[0, keep]).float().log_softmax(-1)
        loss = (goal.exp() * (goal - y)).sum(1).mean()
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


def candidates(obj, ids, kv, base, pred, choice):
    g = obj.finalize.__globals__
    batch = panel(obj, ids)
    model = obj.model
    goal = predict(model, kv, batch)
    active = choice.float()
    grad, _ = switch_gradient(model, base, pred, batch, active * 0.5, goal)
    grad = grad.nan_to_num()
    scale = grad.square().mean().sqrt()
    quiet = choice & (grad <= scale)
    shifted = torch.where(grad.abs() > scale, grad < 0, choice)
    votes = choice & (grad < 0)
    maps = {
        "base": torch.zeros_like(choice),
        "consistent": choice,
        "quiet": quiet,
        "shifted": shifted,
        "votes": votes,
    }
    # Compare the actual switch settings via the forward kernel.
    for name, mask in maps.items():
        live = g["insert"](base, pred, mask)
        guess = predict(model, live, batch)
        loss = (goal.exp() * (goal - guess)).sum(1).mean().item()
        yield name, live, loss, int(mask.sum())
        del live


def evaluate(model, kv, suffixes):
    return torch.stack([logits(model, kv, s, [0])[0] for s in suffixes])


@torch.inference_mode()
def test(count):
    model, tok = load()
    obj = f.codec(OLD.parent / "refine198/compress.py", 1, model, tok)
    g = obj.finalize.__globals__
    rows = []
    for i, (prefix, suffixes) in enumerate(
        examples(tok, f.shard, 8 + count, seed=772361)
    ):
        if i < 8:
            continue
        ids = torch.tensor([prefix], device="cuda")
        _, kv, q = f.prefill(model, ids, 32)
        packet = obj.compress(kv, q, {"input_ids": ids, "context_length": ids.numel()})
        assert not packet[2]
        inner = obj.inner_packet(packet)
        rec = obj.recover(inner)
        if packet[1] is not None:
            rec = g["apply"](rec, packet[1], 1.0)
        pred = g["cross_layers"](obj, inner, rec, g["transfer_weights"](obj.params))
        _, choice = g["read_choice"](packet[0])
        torch.cuda.reset_peak_memory_stats()
        start = f.seconds()
        names = {}
        for name, live, proxy, heads in candidates(obj, ids, kv, rec, pred, choice):
            # Unknown suffixes affect only the diagnostic, never the switch settings.
            names[name] = (evaluate(model, live, suffixes), proxy, heads)
            del live
        y = evaluate(model, kv, suffixes)
        res = {}
        for name, (z, proxy, heads) in names.items():
            kl = (y.exp() * (y - z)).sum(1)
            ok = (y.argmax(-1) == z.argmax(-1)).float()
            res[name] = {
                "kl": kl.tolist(),
                "match": ok.tolist(),
                "proxy": proxy,
                "heads": heads,
            }
        assert not f.hooks(model) and all(p.grad is None for p in model.parameters())
        out = {
            "n": ids.numel(),
            "time": f.seconds() - start,
            "peak": torch.cuda.max_memory_allocated() / 2**30,
            "arms": res,
        }
        rows.append(out)
        print(i, len(prefix), round(out["time"], 3), round(out["peak"], 3), flush=True)
        del rec, pred, kv, q
    loc(f.job, f.shard).write_text(json.dumps(rows, allow_nan=False))


def report(job):
    rows = [r for i in range(16) for r in json.loads(loc(job, i).read_bytes())]
    assert len(rows) == 64
    output = {
        "job": job,
        "prefixes": len(rows),
        "questions": 5 * len(rows),
        "max_peak": max(r["peak"] for r in rows),
        "arms": {},
    }
    for k in rows[0]["arms"]:
        arms = [r["arms"][k] for r in rows]
        kl = torch.tensor([x["kl"] for x in arms])
        ok = torch.tensor([x["match"] for x in arms])
        output["arms"][k] = {
            "kl": float(kl.mean()),
            "match": int(ok.sum()),
            "choice_kl": float(kl[:, :3].mean()),
            "choice_match": int(ok[:, :3].sum()),
            "text_kl": float(kl[:, 3:].mean()),
            "text_match": int(ok[:, 3:].sum()),
            "proxy": sum(x["proxy"] for x in arms) / len(rows),
            "heads": sum(x["heads"] for x in arms) / len(rows),
        }
    print(output)
    (HERE / "results/probe.json").write_text(json.dumps(output, indent=2) + "\n")


if __name__ == "__main__":
    if sys.argv[1] == "test":
        test(int(sys.argv[2]))
    else:
        report(sys.argv[2])
