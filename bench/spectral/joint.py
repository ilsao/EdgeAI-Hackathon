"""Train error-conditioned precision allocation with synthetic continuations."""

import os
import random
import sys
import zlib
from pathlib import Path

import torch
from transformers import DynamicCache

here = Path(__file__).resolve().parent
sys.path.insert(0, str(here.parent / "distill"))
import proxy as p
from alternatives import make
from precision import evidence, shift
from train import add_source_code


@torch.no_grad()
def prepare(model, tok, obj):
    ret = []
    select = obj.select
    orig = obj.pack
    for i in p.examples:
        ids = torch.load(p.tmp / f"prefix{i}", weights_only=True)[None].cuda()
        n = ids.numel()
        _, kv, qs = p.prefill(model, ids, 32)
        saved = []

        def capture(residual, scores, ratio, saved=saved):
            m = select(scores, ratio)
            avg = scores[:, :, 4:-4].mean(-1, True).clamp_min(1e-8)
            norm = (obj.params["sensitivity"][:, :, None] / avg).pow(0.6)
            logits = (scores * norm).clamp_min(1e-11).log() + obj.params["delta"][
                :, :, None
            ]
            saved.extend([int(m.sum()), logits, evidence(obj, residual, scores)])
            return orig(residual, scores, ratio)

        def allrows(scores, ratio):
            m = torch.ones_like(scores, dtype=torch.bool)
            m[:, :, :4] = m[:, :, -4:] = False
            return m

        obj.pack = capture
        obj.select = allrows
        packet = obj.compress(kv, qs, {"input_ids": ids, "context_length": n})
        count, logits, feat = saved
        logits = logits.clone()
        feat = feat.clone()
        hi = obj.decompress(packet)
        blob, side = packet
        zeros = [[0] * 8 for _ in range(36)]
        bits = torch.frombuffer(
            bytearray(zlib.compress(bytes(36 * n))), dtype=torch.uint8
        )
        low = obj.decompress(((zeros, blob[1], blob[2], bits, *blob[4:]), side))
        streams = [
            [(a.clone(), b.clone()) for a, b in zip(l[:2], h[:2])]
            for l, h in zip(low, hi)
        ]
        del hi, low, blob, side, packet
        probes = []
        for j, prompt in enumerate(
            torch.load(p.tmp / f"queries{i}", weights_only=True)
        ):
            answer = p.respond(model, kv, n, prompt, 32 if j < 3 else 12)
            probes.append((prompt, answer, p.logits(model, kv, n, prompt, answer)))
        ret.append((count, logits, feat, streams, probes))
        del kv, qs
        print("prepared", i, n, torch.cuda.max_memory_allocated() / 2**30)
    return ret


def distill(model, sample, weights, probe, tau):
    k, base, feat, streams, _ = sample
    prompt, answer, teacher = probe
    logit = (base + shift(feat, weights))[:, :, 4:-4]
    with torch.no_grad():
        cutoff = logit.flatten().topk(k).values[-1]
        prob = ((logit - cutoff) / tau).sigmoid()
        mass = prob * (1 - prob)
        mass /= mass.sum().clamp_min(1e-7)
    center = ((logit - logit.detach()) * mass).sum()
    soft = ((logit - cutoff - center) / tau).sigmoid()
    high = (logit >= cutoff).float() + (soft - soft.detach())
    low = 1 - high
    scale = (0.18 * weights[:, :, :4].tanh()).exp().view(36, 8, 2, 2)
    layers = []
    for i, layer in enumerate(streams):
        pair = []
        for j, (a, b) in enumerate(layer):
            u = (low[i] * scale[i, :, j, 0, None]).bfloat16()
            v = (high[i] * scale[i, :, j, 1, None]).bfloat16()
            mid = (
                a[:, :, 4:-4] * u[None, :, :, None]
                + b[:, :, 4:-4] * v[None, :, :, None]
            )
            pair.append(torch.cat([a[:, :, :4], mid, a[:, :, -4:]], 2))
        layers.append(tuple(pair))
    seq = torch.tensor([prompt + answer[:-1]], device="cuda")
    cache = DynamicCache.from_legacy_cache(layers)
    pred = model(
        input_ids=seq, past_key_values=cache, use_cache=True, logits_to_keep=len(answer)
    )
    lp = pred.logits[0].float().log_softmax(-1)
    return (teacher.exp() * (teacher - lp)).sum(-1).mean()


def train():
    os.environ["PROSE_JOB"] = "1017007"
    p.prepare(5183420)
    add_source_code(655320, 2)
    model, tok = p.load_model(), p.tokenizer()
    model.requires_grad_(False)
    obj = p.codec(p.ROOT / "highrate/submissions/latent/compress.py", 1, model, tok)
    obj = make(obj, os.getenv("VARIANT", "dim384x8"))
    dataset = prepare(model, tok, obj)
    weights = torch.zeros(
        36, 8, 5 + dataset[0][2].size(-1), device="cuda", requires_grad=True
    )
    opt = torch.optim.Adam([weights], lr=0.032, betas=(0.85, 0.98))
    rng = random.Random(79131 + p.idx)
    tasks = [(t, j) for t in range(len(dataset)) for j in range(6)]
    out = p.WORK / "spectral" / os.environ["SLURM_ARRAY_JOB_ID"]
    out.mkdir(exist_ok=True, parents=True)
    snapshots = []
    for epoch, tau in enumerate((0.35, 0.26, 0.18, 0.13)):
        rng.shuffle(tasks)
        losses = []
        for t, j in tasks:
            opt.zero_grad(set_to_none=True)
            with torch.nn.attention.sdpa_kernel(torch.nn.attention.SDPBackend.MATH):
                loss = distill(model, dataset[t], weights, dataset[t][-1][j], tau)
            loss.backward()
            with torch.no_grad():
                g = weights.grad
                assert g.isfinite().all()
                g /= g.norm().clamp_min(1e-7)
                g += 0.004 * weights
                opt.step()
                weights[:, :, 4] -= weights[:, :, 4].mean()
                weights.clamp_(-2, 2)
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
    train()
