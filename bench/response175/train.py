"""Offline calibration on a separate set of RACE train articles with the frozen model."""

import json
import random
import sys
from pathlib import Path

import torch
from affine import calibrate, stats
from dev import baseline, f, trajectory
from dev_variants175 import configure
from probes import queries, teacher
from training import examples
from transformers import DynamicCache

HERE = Path(__file__).resolve().parent
DATA = f.WORK / "response175"


def logits(model, layers, suffix, answer):
    cache = DynamicCache.from_legacy_cache(layers)
    ids = torch.tensor([suffix + answer[:-1]], device="cuda")
    out = model(
        input_ids=ids, past_key_values=cache, use_cache=True, logits_to_keep=len(answer)
    )
    return out.logits[0].float()


@torch.no_grad()
def make_data(model, tok, count):
    dataset = []
    obj = baseline(model, tok)
    configure(obj)
    obj.priority, obj.error, obj.budget = 0.5, 0.35, 16
    for i, (prefix, questions) in enumerate(examples(tok, f.shard, count)):
        ids = torch.tensor([prefix], device="cuda")
        _, kv, q = f.prefill(model, ids, 32)
        peaks = torch.stack([r[-1] for r in teacher(kv, queries(obj, kv, ids))])
        st = obj.prepare(kv, q, {"input_ids": ids})
        with torch.inference_mode():
            packet = obj.finalize(kv, obj.allocate(kv, *st, peaks))
        del st
        layers = [(k.clone(), v.clone()) for k, v, _ in obj.decompress(packet)]
        goal = []
        for j, s in enumerate(questions):
            answer = trajectory(model, kv, s, 4 if j < 3 else 12)
            y = logits(model, kv, s, answer)
            goal.append((s, answer, y))
        dataset.append((layers, stats(layers), goal))
        del kv, packet, peaks
        print(
            "input", i, len(prefix), round(torch.cuda.max_memory_allocated() / 2**30, 2)
        )
    return dataset


def train(count):
    model, tok = f.load_model(), f.tokenizer()
    model.requires_grad_(False)
    dataset = make_data(model, tok, count)
    params = torch.zeros(36, 2, 2, 8, 128, device="cuda", requires_grad=True)
    opt = torch.optim.Adam([params], lr=0.023, betas=(0.85, 0.98))
    rng = random.Random(129934 + f.shard)
    dest = DATA / f.job
    dest.mkdir(exist_ok=True)
    order = [(i, j) for i in range(count) for j in range(5)]
    results = []
    for epoch in range(4):
        rng.shuffle(order)
        vals = []
        for i, j in order:
            orig, scales, tasks = dataset[i]
            s, answer, goal = tasks[j]
            opt.zero_grad(set_to_none=True)
            layers = calibrate(orig, scales, 0.18 * params.tanh())
            out = logits(model, layers, s, answer)
            t = 2.0 if j < 3 else 1.4
            p = (goal / t).log_softmax(-1)
            loss = (p.exp() * (p - (out / t).log_softmax(-1))).sum(-1).mean()
            loss.backward()
            with torch.no_grad():
                g = params.grad
                assert g.isfinite().all()
                g /= g.norm().clamp_min(1e-6)
                g += 0.001 * params
                opt.step()
                params.clamp_(-2, 2)
                vals.append(float(loss))
            del layers, out, loss
        results.append(0.18 * params.detach().cpu().tanh())
        torch.save(torch.stack(results), dest / f"{f.shard}.pt")
        print(
            "epoch",
            epoch,
            round(sum(vals) / len(vals), 5),
            round(torch.cuda.max_memory_allocated() / 2**30, 2),
        )


def report(job):
    values = torch.stack(
        [torch.load(DATA / job / f"{i}.pt", weights_only=True) for i in range(16)]
    )
    w = values.mean(0)
    assert torch.isfinite(w).all()
    torch.save(w, DATA / job / "coef.pt")
    info = {
        "train": job,
        "num": 16,
        "rms": w.square().flatten(1).mean(1).sqrt().tolist(),
    }
    print(info)
    (HERE / "results" / f"{job}.json").write_text(json.dumps(info, indent=2) + "\n")


if __name__ == "__main__":
    if sys.argv[1] == "report":
        report(sys.argv[2])
    else:
        train(int(sys.argv[1]))
