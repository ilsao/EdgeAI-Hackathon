"""Disjoint, answer-free calibration of conditionally gated channel corrections."""

import random
import sys

import torch
from dev import trajectory
from probe185 import groups
from shared185 import f, folder, predecessor, write
from training import examples
from transformers import DynamicCache


def logits(model, layers, suffix, answer):
    cache = DynamicCache.from_legacy_cache(layers)
    x = torch.tensor([suffix + answer[:-1]], device="cuda")
    return (
        model(
            input_ids=x,
            past_key_values=cache,
            use_cache=True,
            logits_to_keep=len(answer),
        )
        .logits[0]
        .float()
    )


def adapt(layers, mask, params, scales):
    out = []
    for i, (k, v, *_) in enumerate(layers):
        sel = mask[i, :, 4:-4]
        pair = []
        for j, x in enumerate((k, v)):
            # One parameter set for prediction-only, another for product-coded rows.
            s = params[i, j]
            code = sel.clamp_max(1).long()
            head = torch.arange(8, device=sel.device)[:, None]
            b, a = s[head, code].unbind(2)
            mid = x[0, :, 4:-4]
            dz = mid * a.bfloat16() + (b.bfloat16() * scales[i, j, :, None].bfloat16())
            part = mid + dz * (sel != 2)[:, :, None]
            pair.append(torch.cat([x[:, :, :4], part[None], x[:, :, -4:]], 2))
        out.append(tuple(pair) + tuple(layers[i][2:]))
    return out


@torch.no_grad()
def collect(model, tok, n):
    obj = predecessor(model, tok)
    data = []
    for i, (prefix, qs) in enumerate(examples(tok, f.shard, n, seed=885092)):
        ids = torch.tensor([prefix], device="cuda")
        _, kv, q = f.prefill(model, ids, 32)
        with torch.inference_mode():
            packet = obj.compress(
                kv, q, {"input_ids": ids, "context_length": len(prefix)}
            )
            mask = groups(obj.inner_packet(packet))
            rec = obj.decompress(packet)
        layers = [(k.clone(), v.clone()) for k, v, _ in rec]
        del rec
        scales = obj.encode_packet.__globals__["stats"](layers)
        sel = mask.clone()

        # Include recall questions with different formats. Only training articles are used.
        def token(s, tok=tok):
            return tok.encode(s, add_special_tokens=False)

        tail = tok.apply_chat_template(
            [{"role": "user", "content": "TEXT"}],
            tokenize=False,
            add_generation_prompt=True,
            enable_thinking=False,
        ).split("TEXT")[1]
        anchor = len(prefix) * (1 + (7 * i + 3 * f.shard) % 15) // 17
        qs.append(
            token("\n\nContinue the following quote in the original words.\n")
            + prefix[anchor : anchor + 17]
            + token(tail)
        )
        targets = []
        for j, s in enumerate(qs):
            ans = trajectory(model, kv, s, 3 if j < 3 else 9)
            y = logits(model, kv, s, ans).bfloat16()
            targets.append((s, ans, y))
        data.append((layers, sel, scales, targets))
        del kv, packet, q
        print(
            "calibrate",
            i,
            len(prefix),
            round(torch.cuda.max_memory_allocated() / 2**30, 2),
        )
    return data


def train(n):
    torch.cuda.set_per_process_memory_fraction(0.82)
    model, tok = f.load_model(), f.tokenizer()
    model.requires_grad_(False)
    data = collect(model, tok, n)
    params = torch.zeros(36, 2, 8, 2, 2, 128, device="cuda", requires_grad=True)
    opt = torch.optim.Adam([params], lr=0.019, betas=(0.85, 0.98))
    rng = random.Random(16339 + f.shard)
    order = [(i, j) for i in range(n) for j in range(6)]
    save = []
    trend = []
    for epoch in range(4):
        rng.shuffle(order)
        vals = []
        for i, j in order:
            orig, mask, scales, tasks = data[i]
            s, ans, goal = tasks[j]
            opt.zero_grad(set_to_none=True)
            layers = adapt(orig, mask, 0.18 * params.tanh(), scales)
            pred = logits(model, layers, s, ans)
            temp = 1.85 if j < 3 else 1.5
            ref = (goal.float() / temp).log_softmax(-1)
            loss = (ref.exp() * (ref - (pred / temp).log_softmax(-1))).sum(-1).mean()
            loss.backward()
            with torch.no_grad():
                grad = params.grad
                assert grad.isfinite().all()
                grad /= grad.norm().clamp_min(1e-6)
                grad += 0.0006 * params
                opt.step()
                params.clamp_(-2, 2)
                vals.append(float(loss))
            del layers, pred, loss
        value = 0.18 * params.detach().cpu().tanh()
        save.append(value)
        trend.append(sum(vals) / len(vals))
        print(
            "epoch",
            epoch,
            trend[-1],
            round(torch.cuda.max_memory_allocated() / 2**30, 2),
        )
    torch.save((torch.stack(save), trend), folder() / f"affine-{f.shard}.pt")


def merge(job):
    sources = sorted(folder(job).glob("affine-*.pt"))
    assert len(sources) == 16
    coef, metrics = zip(*(torch.load(p, weights_only=True) for p in sources))
    params = torch.stack(coef).mean(0)
    assert torch.isfinite(params).all()
    torch.save(params, folder(job) / "adapter.pt")
    write(
        job + "-train",
        {
            "shards": 16,
            "mean_loss": torch.tensor(metrics).mean(0).tolist(),
            "rms": params.square().flatten(1).mean(1).sqrt().tolist(),
        },
    )


if __name__ == "__main__":
    merge(sys.argv[2]) if sys.argv[1] == "report" else train(int(sys.argv[1]))
