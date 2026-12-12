"""Fit head-specific calibration for high and low precision positions."""

import os
import random
import sys
import zlib
from pathlib import Path

import numpy as np
import torch
from transformers import DynamicCache

here = Path(__file__).resolve().parent
sys.path.insert(0, str(here.parent / "distill"))
import proxy as p
from adjust import adjust
from experiments import configure
from train import add_source_code


@torch.no_grad()
def data(model, tok, obj):
    result = []
    for i in p.examples:
        ids = torch.load(p.tmp / f"prefix{i}", weights_only=True)[None].cuda()
        n = ids.numel()
        _, kv, qs = p.prefill(model, ids, 32)
        packet = obj.compress(kv, qs, {"input_ids": ids, "context_length": n})
        student = obj.decompress(packet)
        bits = np.frombuffer(zlib.decompress(packet[0][3].numpy()), dtype=np.uint8)
        mask = torch.from_numpy(np.unpackbits(bits).reshape(36, 8, n)).cuda().bool()
        probes = []
        for j, prompt in enumerate(
            torch.load(p.tmp / f"queries{i}", weights_only=True)
        ):
            answer = p.respond(model, kv, n, prompt, 36 if j < 3 else 12)
            probes.append((prompt, answer, p.logits(model, kv, n, prompt, answer)))
        result.append((n, mask, student, probes))
        del kv, qs, packet
        print("prepared", i, n)
    return result


def run():
    os.environ["PROSE_JOB"] = "1017007"
    p.prepare(934087)
    add_source_code(27708, 2)
    model, tok = p.load_model(), p.tokenizer()
    model.requires_grad_(False)
    obj = configure(p.engine("standalone", model, tok), os.environ["VARIANT"])
    dataset = data(model, tok, obj)
    weights = torch.zeros(36, 2, 2, 8, device="cuda", requires_grad=True)
    opt = torch.optim.Adam([weights], lr=0.032, betas=(0.85, 0.98))
    rng = random.Random(2818 + p.idx)
    tasks = [(t, j) for t in range(len(dataset)) for j in range(6)]
    out = p.WORK / "latent" / os.environ["SLURM_ARRAY_JOB_ID"]
    out.mkdir(exist_ok=True, parents=True)
    snapshots = []
    for epoch in range(4):
        rng.shuffle(tasks)
        losses = []
        for t, j in tasks:
            _n, mask, student, probes = dataset[t]
            prompt, answer, teacher = probes[j]
            opt.zero_grad(set_to_none=True)
            scale = (0.2 * weights.tanh()).exp()
            quant = adjust(student, mask, scale)
            cache = DynamicCache.from_legacy_cache([pair[:2] for pair in quant])
            seq = torch.tensor([prompt + answer[:-1]], device="cuda")
            with torch.nn.attention.sdpa_kernel(torch.nn.attention.SDPBackend.MATH):
                pred = model(
                    input_ids=seq,
                    past_key_values=cache,
                    use_cache=True,
                    logits_to_keep=len(answer),
                )
                lp = pred.logits[0].float().log_softmax(-1)
                loss = (teacher.exp() * (teacher - lp)).sum(-1).mean()
            loss.backward()
            with torch.no_grad():
                g = weights.grad
                assert g.isfinite().all()
                g /= g.norm().clamp_min(1e-7)
                g += 0.01 * weights
                opt.step()
                weights.clamp_(-2, 2)
                losses.append(float(loss))
            del cache, quant, pred, lp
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
