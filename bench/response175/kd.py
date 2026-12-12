"""Learn a second set of affine parameters using normalized residual streams as targets."""

import random
import sys

import torch
from train import (
    DATA,
    baseline,
    calibrate,
    configure,
    f,
    queries,
    report,
    stats,
    teacher,
    trajectory,
)
from training import examples
from transformers import DynamicCache


def response(model, layers, s, answer):
    cache = DynamicCache.from_legacy_cache(layers)
    ids = torch.tensor([s + answer[:-1]], device="cuda")
    out = model(
        input_ids=ids,
        past_key_values=cache,
        use_cache=True,
        output_hidden_states=True,
        logits_to_keep=len(answer),
    )
    activations = torch.stack(out.hidden_states[4::4])[:, 0]
    # Unit-normalize residuals for a comparable objective across depths.
    vectors = torch.nn.functional.normalize(activations.float(), dim=-1)
    return out.logits[0].float(), vectors


@torch.no_grad()
def prepare(model, tok, count):
    data = []
    obj = baseline(model, tok)
    configure(obj)
    obj.priority, obj.error, obj.budget = 0.5, 0.35, 16
    for i, (prefix, qs) in enumerate(examples(tok, f.shard, count, seed=21561)):
        ids = torch.tensor([prefix], device="cuda")
        _, kv, q = f.prefill(model, ids, 32)
        peaks = torch.stack([r[-1] for r in teacher(kv, queries(obj, kv, ids))])
        st = obj.prepare(kv, q, {"input_ids": ids})
        with torch.inference_mode():
            packet = obj.finalize(kv, obj.allocate(kv, *st, peaks))
        del st
        layers = [(k.clone(), v.clone()) for k, v, _ in obj.decompress(packet)]
        targets = []
        for j, s in enumerate(qs):
            answer = trajectory(model, kv, s, 4 if j < 3 else 12)
            pred, states = response(model, kv, s, answer)
            targets.append((s, answer, pred, states.bfloat16()))
        data.append((layers, stats(layers), targets))
        del kv, packet, peaks
        print(
            "input", i, len(prefix), round(torch.cuda.max_memory_allocated() / 2**30, 2)
        )
    return data


def train(count):
    model, tok = f.load_model(), f.tokenizer()
    model.requires_grad_(False)
    data = prepare(model, tok, count)
    params = torch.zeros(36, 2, 2, 8, 128, device="cuda", requires_grad=True)
    opt = torch.optim.Adam([params], lr=0.020, betas=(0.85, 0.98))
    rng = random.Random(27459 + f.shard)
    dest = DATA / f.job
    dest.mkdir(exist_ok=True)
    order = [(i, j) for i in range(count) for j in range(5)]
    result = []
    for epoch in range(4):
        rng.shuffle(order)
        tot = []
        for i, j in order:
            orig, scales, tasks = data[i]
            s, answer, goal, states = tasks[j]
            opt.zero_grad(set_to_none=True)
            layers = calibrate(orig, scales, 0.18 * params.tanh())
            out, x = response(model, layers, s, answer)
            t = 2.5
            p = (goal / t).log_softmax(-1)
            kl = (p.exp() * (p - (out / t).log_softmax(-1))).sum(-1).mean()
            err = (x - states.float()).square().sum(-1)
            loss = (
                0.3 * torch.log(kl + 0.04)
                + 0.35 * torch.log(err + 0.005).mean()
                + 0.35 * torch.log(err[:, -len(answer) :] + 0.005).mean()
            )
            loss.backward()
            with torch.no_grad():
                g = params.grad
                assert g.isfinite().all()
                g /= g.norm().clamp_min(1e-6)
                g += 0.00075 * params
                opt.step()
                params.clamp_(-2, 2)
                tot.append((float(kl), float(err.mean())))
            del layers, out, x, loss, kl, err
        result.append(0.18 * params.detach().cpu().tanh())
        torch.save(torch.stack(result), dest / f"{f.shard}.pt")
        print(
            "epoch",
            epoch,
            torch.tensor(tot).mean(0).tolist(),
            round(torch.cuda.max_memory_allocated() / 2**30, 2),
        )


if __name__ == "__main__":
    if sys.argv[1] == "report":
        report(sys.argv[2])
    else:
        train(int(sys.argv[1]))
