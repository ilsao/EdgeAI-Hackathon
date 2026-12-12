"""Fit a compact gate from synthetic probes and standard library code."""

import os
import random
import sys
from pathlib import Path

import torch

here = Path(__file__).resolve().parent
sys.path.insert(0, str(here.parent / "distill"))
import train as base

# isort: split
import proxy as p
from experiments import configure
from gate import features, gate


@torch.no_grad()
def data(model, tok, obj):
    result = []
    keep = obj.select
    for i in p.examples:
        ids = torch.load(p.tmp / f"prefix{i}", weights_only=True)[None].cuda()
        n = ids.numel()
        _, kv, qs = p.prefill(model, ids, 32)
        scores = obj.importance(kv, qs, {"input_ids": ids, "context_length": n}).clone()
        avg = scores[:, :, 4:-4].mean(-1, True).clamp_min(1e-8)
        norm = (obj.params["sensitivity"][:, :, None] / avg).pow(0.6)
        initial = (scores * norm).clamp_min(1e-11).log() + obj.params["delta"][
            :, :, None
        ]
        feat = features(obj, kv, scores)
        k = int(keep(scores, obj.ratio).sum())
        mask = torch.ones_like(scores, dtype=torch.bool)
        mask[:, :, :4] = mask[:, :, -4:] = False
        obj.select = lambda *args, mask=mask: mask
        restored = obj.restore(obj.pack(kv, scores, obj.ratio))
        quant = [(x.clone(), y.clone()) for x, y, _ in restored]
        del restored
        probes = []
        for j, prompt in enumerate(
            torch.load(p.tmp / f"queries{i}", weights_only=True)
        ):
            answer = p.respond(model, kv, n, prompt, 32 if j < 3 else 12)
            probes.append((prompt, answer, p.logits(model, kv, n, prompt, answer)))
        result.append((n, k, initial, quant, feat, probes))
        del kv, qs, scores
        print("prepared", i, n)
    return result


def run():
    os.environ["PROSE_JOB"] = "1017007"
    p.prepare(4032717)
    base.add_source_code(920731, 3)
    model, tok = p.load_model(), p.tokenizer()
    model.requires_grad_(False)
    obj = configure(p.engine("standalone", model, tok), os.getenv("TYPE", "f12"))
    dataset = data(model, tok, obj)
    start = torch.zeros(36, 8, 3 + dataset[0][4].size(-1), device="cuda")
    start[:, :, :2] = (
        (obj.params["factor"].log() / 0.2).clamp(-0.99, 0.99).atanh().permute(1, 2, 0)
    )
    weights = start.clone().requires_grad_()
    opt = torch.optim.Adam([weights], lr=0.035, betas=(0.85, 0.98))
    rng = random.Random(1349 + p.idx)
    tasks = [(t, j) for t in range(len(dataset)) for j in range(6)]
    out = p.WORK / "latent" / os.environ["SLURM_ARRAY_JOB_ID"]
    out.mkdir(exist_ok=True, parents=True)
    snapshots = []
    for epoch, tau in enumerate((0.32, 0.24, 0.17, 0.12)):
        rng.shuffle(tasks)
        losses = []
        for t, j in tasks:
            n, k, initial, quant, feat, probes = dataset[t]
            opt.zero_grad(set_to_none=True)
            delta = gate(feat, weights[:, :, 3:])
            params = weights[:, :, [2, 0, 1]].permute(2, 0, 1)
            with torch.no_grad():
                logits = (initial + params[0, :, :, None] + delta)[:, :, 4:-4]
                threshold = logits.flatten().topk(k).values[-1]
                probs = ((logits - threshold) / tau).sigmoid()
                mass = probs * (1 - probs)
                mass /= mass.sum().clamp_min(1e-8)
            shift = ((delta - delta.detach())[:, :, 4:-4] * mass).sum()
            pair = (n, k, initial + delta - shift, quant, probes)
            with torch.nn.attention.sdpa_kernel(torch.nn.attention.SDPBackend.MATH):
                loss = base.distill(model, pair, params, probes[j], tau)
            loss.backward()
            with torch.no_grad():
                g = weights.grad
                assert g.isfinite().all()
                g /= g.norm().clamp_min(1e-7)
                g += 0.003 * (weights - start)
                opt.step()
                weights[:, :, 2] -= weights[:, :, 2].mean()
                weights.clamp_(-2.5, 2.5)
                losses.append(float(loss))
        snapshots.append(weights.detach().cpu().clone())
        torch.save(torch.stack(snapshots), out / f"{p.idx}.pt")
        print(
            "epoch",
            epoch,
            sum(losses) / len(losses),
            "peak",
            torch.cuda.max_memory_allocated() / 2**30,
        )


if __name__ == "__main__":
    run()
