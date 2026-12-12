"""Calibrate global per-head sensitivity on independent, synthetic text."""

import os
import sys
from pathlib import Path

import torch
from transformers import DynamicCache

if "PROSE_JOB" in os.environ:
    from prose import make
else:
    from synthetic import make
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from common import WORK, load_model, prefill, tokenizer


def gradients(model, kv, tok, probes):
    # Independent questions, one causal continuation at a time. No gradients on weights.
    importance = []
    n = kv[0][0].size(2)
    for probe, answer in probes:
        targets = tok.encode(answer, add_special_tokens=False)
        ids = torch.tensor([probe + targets[:-1]], device="cuda")
        xs = [x.detach().requires_grad_() for layer in kv for x in layer]
        cache = DynamicCache.from_legacy_cache(list(zip(xs[::2], xs[1::2])))
        out = model(
            input_ids=ids,
            past_key_values=cache,
            use_cache=True,
            logits_to_keep=len(targets),
        )
        loss = torch.nn.functional.cross_entropy(
            out.logits[0].float(), torch.tensor(targets, device="cuda")
        )
        grad = torch.autograd.grad(loss, xs)
        scores = []
        for x, g in zip(xs, grad):
            x, g = x[0, :, 8 : n - 8].float(), g[0, :, 8 : n - 8].float()
            # Expected first-order error of deleting or quantizing a row.
            drop = (x * g).sum(-1)
            noise = g.norm(dim=-1) * x.std(dim=-1)
            scores.append(
                torch.stack(
                    [
                        drop.abs().sum(-1),
                        drop.norm(dim=-1),
                        noise.sum(-1),
                        noise.norm(dim=-1),
                    ],
                    -1,
                )
            )
        res = torch.stack(scores).reshape(36, 2, 8, -1).permute(0, 2, 1, 3)
        importance.append(res / res.sum((0, 1), keepdim=True).clamp_min(1e-10))
        del out, loss, grad, xs, cache
    return torch.stack(importance).cpu()


def main():
    shard = int(os.environ["SLURM_ARRAY_TASK_ID"])
    folder = WORK / "transfer" / os.environ["SLURM_ARRAY_JOB_ID"]
    folder.mkdir(exist_ok=True, parents=True)
    model, tok = load_model(), tokenizer()
    model.requires_grad_(False)
    scores = []
    for i in range(shard, 64, 16):
        ids, probes = make(tok, i, 2823307)
        with torch.no_grad():
            _, kv, _ = prefill(model, torch.tensor([ids], device="cuda"), 32)
        scores.append(gradients(model, kv, tok, probes))
        del kv
        print("trained", i)
    torch.save(torch.cat(scores), folder / f"{shard}.pt")


if __name__ == "__main__":
    main()
