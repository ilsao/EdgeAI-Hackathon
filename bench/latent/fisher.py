"""Estimate a task-independent local distortion measure on generated text and Python."""

import os
import sys
from pathlib import Path

import torch

here = Path(__file__).resolve().parent
sys.path.insert(0, str(here.parent / "distill"))
import proxy as p
from train import add_source_code
from transformers import DynamicCache


def estimate(model, kv, question, answer, metric):
    n = kv[0][0].size(2)
    inputs = [x.detach().requires_grad_() for pair in kv for x in pair]
    cache = DynamicCache.from_legacy_cache(list(zip(inputs[::2], inputs[1::2])))
    ids = torch.tensor([question + answer[:-1]], device="cuda")
    out = model(
        input_ids=ids, past_key_values=cache, use_cache=True, logits_to_keep=len(answer)
    )
    lp = out.logits[0].float().log_softmax(-1)
    # Sample output directions of the Fisher matrix using the teacher itself.
    # Temper very peaked distributions to include answer-copying heads.
    choices = torch.multinomial((lp.detach() * 0.7).softmax(-1), 2, replacement=True)
    y = lp.gather(1, choices).sum()
    grad = torch.autograd.grad(y, inputs)
    pos = torch.arange(n, device="cuda")
    angle = pos[:, None] * 1e6 ** (-torch.arange(0, 128, 2, device="cuda") / 128)
    co, si = angle.cos(), angle.sin()
    for i in range(36):
        a, b = grad[2 * i][0].float().chunk(2, -1)
        g = torch.cat(
            (
                torch.cat((a * co + b * si, b * co - a * si), -1),
                grad[2 * i + 1][0].float(),
            ),
            0,
        )[:, 4:-4]
        cov = g.transpose(1, 2) @ g
        energy = cov.diagonal(dim1=-1, dim2=-2).sum(-1)
        metric[i] += cov / energy.clamp_min(1e-15)[:, None, None]
    del grad, inputs, out, cache


def run():
    os.environ["PROSE_JOB"] = "1017007"
    torch.manual_seed(17240 + p.idx)
    p.prepare(6528471)
    add_source_code(380721, 3)
    model, _tok = p.load_model(), p.tokenizer()
    model.requires_grad_(False)
    metric = torch.zeros(36, 16, 128, 128, device="cuda")
    for i in p.examples:
        ids = torch.load(p.tmp / f"prefix{i}", weights_only=True)[None].cuda()
        with torch.no_grad():
            _, kv, _ = p.prefill(model, ids, 32)
        prompts = torch.load(p.tmp / f"queries{i}", weights_only=True)
        for j, prompt in enumerate(prompts):
            with torch.no_grad():
                answer = p.respond(model, kv, ids.size(1), prompt, 32 if j < 3 else 12)
            with torch.nn.attention.sdpa_kernel(torch.nn.attention.SDPBackend.MATH):
                estimate(model, kv, prompt, answer, metric)
        del kv
        print("observed", i, torch.cuda.max_memory_allocated() / 2**30)
    dest = p.WORK / "latent" / os.environ["SLURM_ARRAY_JOB_ID"]
    dest.mkdir(exist_ok=True, parents=True)
    torch.save(metric.cpu(), dest / f"{p.idx}.pt")


if __name__ == "__main__":
    run()
