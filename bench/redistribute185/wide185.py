"""Prompt-side development. Evaluate exact greedy prefix preservation up to 96 steps."""

import json
import sys
from contextlib import ExitStack
from pathlib import Path

import torch
from continuation import complete_batched
from panel176 import items, load, size
from shared185 import f, folder
from trade185 import codec, scores_row
from transformers import DynamicCache

HERE = Path(__file__).resolve().parent


def measure_long(obj, kv, ids, extend):
    ids = ids.reshape(1, -1).cuda()
    n = ids.numel()
    cache = DynamicCache.from_legacy_cache(
        [(k[:, :, :-1], v[:, :, :-1]) for k, v in kv]
    )
    token = ids[:, -1:]
    # Continuation probes are transient. The packet stores only quantized KV residuals.
    tokens = []
    samples = [[] for _ in kv]
    stops = obj.model.generation_config.eos_token_id
    stops = set(stops if isinstance(stops, (tuple, list)) else [stops])

    with ExitStack() as stack:

        def hook(mod, args, kw, out):
            h = kw["hidden_states"]
            q = mod.q_norm(mod.q_proj(h).view(1, -1, 32, 128)).transpose(1, 2)
            co, si = kw["position_embeddings"]
            a, b = q.chunk(2, -1)
            q = q * co[:, None] + torch.cat((-b, a), -1) * si[:, None]
            samples[mod.layer_idx].append(q[0, :, 0])

        for layer in obj.model.model.layers:
            h = layer.self_attn.register_forward_hook(hook, with_kwargs=True)
            stack.callback(h.remove)
        for t in range(72 if extend else obj.steps):
            tokens.append(token)
            pos = token.new_tensor([n - 1 + t])
            out = obj.model(
                input_ids=token,
                past_key_values=cache,
                cache_position=pos,
                position_ids=pos[None],
                attention_mask={
                    "full_attention": torch.ones(
                        1, 32, 1, n + t, dtype=torch.bool, device=ids.device
                    )
                    if extend
                    else None
                },
                use_cache=True,
                logits_to_keep=1,
            )
            p = out.logits[0, -1].float().softmax(-1)

            token = p.argmax().view(1, 1)
            if token.item() in stops:
                break

    def capture(width):

        obs = []
        stats = []
        for i, group in enumerate(samples):
            q = (
                torch.stack(group[:width], 0)
                .view(width, 8, 4, 128)
                .transpose(0, 1)
                .flatten(1, 2)
            )
            k, v = cache.layers[i].keys[0], cache.layers[i].values[0]
            k, v = k[:, : n - 1 + width], v[:, : n - 1 + width]
            logits = (q @ k.transpose(1, 2)).float() / 128**0.5
            right = logits[:, :, n - 1 :]
            pos = torch.arange(width, device=q.device)
            right.masked_fill_(
                pos.repeat_interleave(4)[:, None] < pos[None, :], -torch.inf
            )
            att = logits.softmax(-1)
            peak = att[:, :, :n].amax(1)
            strength = v[:, :n].float().norm(dim=-1)
            stats.append(peak * strength / strength.mean().clamp_min(1e-8))
            obs.append(
                (q, right.contiguous(), v[:, n - 1 :].clone(), att.bfloat16() @ v)
            )
        return torch.stack(stats), obs

    width = len(samples[0])
    peaks, obs = capture(min(width, obj.steps))
    full = obs if width <= obj.steps else capture(width)[1]
    return peaks, obs, full, torch.cat(tokens, dim=1)


class Identity:
    def decode(self, tokens, **kwargs):
        return list(tokens)


def realize(model, kv, ids, limit):
    n = ids.numel() - 1
    pairs = [tuple(x[:, :, :n] for x in group) for group in kv]
    return complete_batched(model, Identity(), pairs, ids, n, limit)


def compare(a, b):
    agree = 0
    for x, y in zip(a, b):
        if x != y:
            break
        agree += 1
    return {
        "equal": int(a == b),
        "prefix": agree / len(a),
        "first": int(agree > 0),
        "length": len(a),
    }


@torch.inference_mode()
def evaluate(tag, limit):
    model, tok = load()
    kit = codec(model, tok)
    glob = kit.finalize.__globals__
    orig = glob["measure"]
    out = []
    if limit == 15:
        source = "1024885" if f.shard < 8 else "1024886"
        out = json.loads((folder(source) / f"direct-{f.shard}.json").read_bytes())
        assert len(out) == 5
    for mode, ix, ids in items("direct", limit):
        if limit == 15 and ix < 5:
            assert out[ix]["n"] == ids.numel() and out[ix]["ix"] == ix
            continue
        n = ids.numel()
        row = scores_row(mode, ix, ids)
        kit.importance = lambda *args, row=row: row["scores"].cuda()
        _, cap = torch.load(f.tmp / f"suffix{ix}", weights_only=True)
        cap = min(96, cap)
        torch.cuda.reset_peak_memory_stats()
        _, kv, q = f.prefill(model, ids, 32)
        a = realize(model, kv, ids, cap)
        targets = ids.new_tensor([[ids[0, -1].item()] + a[:-1]])
        teacher = glob["local_logits"](model, kv, targets)
        data = {}
        for name, fn in (("lift185", orig), ("long", measure_long)):
            glob["measure"] = fn
            start = f.seconds()
            packet = kit.compress(kv, q, {"input_ids": ids, "context_length": n})
            sec = f.seconds() - start
            layers = kit.decompress(packet)
            predicted = realize(model, layers, ids, cap)
            y = glob["local_logits"](model, layers, targets)
            kl = (teacher.exp() * (teacher - y)).sum(-1)
            match = (teacher.argmax(-1) == y.argmax(-1)).float()
            data[name] = {
                **compare(a, predicted),
                "kl": float(kl.mean()),
                "agree": float(match.mean()),
                "seconds": sec,
                "cost": size(packet),
            }
            del layers, packet
        peak = torch.cuda.max_memory_allocated() / 2**30
        print(
            "prompt",
            ix,
            n,
            len(a),
            round(peak, 2),
            [r["equal"] for r in data.values()],
            flush=True,
        )
        out.append({"ix": ix, "n": n, "data": data, "peak": peak})
        del kv, q, teacher, row, targets
    (folder() / f"{tag}-{f.shard}.json").write_text(json.dumps(out, allow_nan=False))


def report(tag, ids):
    jobs = ids.split(",")
    rows = [
        r
        for i in range(16)
        for r in json.loads((folder(jobs[i // 8]) / f"{tag}-{i}.json").read_bytes())
    ]
    assert len(rows) == (80 if tag == "direct" else 240)
    results = {"jobs": jobs, "n": len(rows), "peak": max(x["peak"] for x in rows)}
    for k in ("lift185", "long"):
        vals = [x["data"][k] for x in rows]
        result = {q: sum(x[q] for x in vals) / len(vals) for q in vals[0]}
        result.update(
            ratio=147456 * sum(x["n"] for x in rows) / sum(x["cost"] for x in vals),
            max_time=max(x["seconds"] for x in vals),
        )
        results[k] = result
    print(results)
    (HERE / f"{tag}.json").write_text(
        json.dumps(results, indent=2, allow_nan=False) + "\n"
    )


if __name__ == "__main__":
    if len(sys.argv) > 2:
        report(*sys.argv[1:])
    else:
        evaluate(sys.argv[1], 5 if sys.argv[1] == "direct" else 15)
