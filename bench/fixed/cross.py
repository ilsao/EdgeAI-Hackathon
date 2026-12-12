"""Compress a learned dense channel-mixing correction by per-head truncated SVD."""

import os
import random
import sys

import torch
from channels import collect, inputs, p, rotary
from transformers import DynamicCache

root = p.WORK / "fixed"


def cross_adjust(parts, layers, first, second=None):
    n = layers[0][0].size(2)
    pos = torch.arange(n, device="cuda")
    out = []
    for i, (x, z, std, sel) in enumerate(parts):
        # Unrotate K, then permit each output channel to use both K and V of the same head.
        source = torch.cat((z[:8], z[8:]), -1)
        value = source @ first[i].bfloat16()
        if second is not None:
            value = value @ second[i].bfloat16()
        shift = torch.cat(value.chunk(2, -1), 0).float()
        y = x + (std * shift).to(x.dtype)
        k, v, m = layers[i]
        key = torch.cat(
            [
                k[:, :, :4],
                rotary(y[:8, 4:-4], pos[4:-4])[None].bfloat16(),
                k[:, :, -4:],
            ],
            2,
        )
        value = torch.cat([v[:, :, :4], y[None, 8:, 4:-4], v[:, :, -4:]], 2)
        out.append((key, value, m))
    return out


def train():
    inputs()
    model = p.load_model()
    model.requires_grad_(False)
    obj = p.codec(
        p.ROOT / "highrate/submissions/channelwise/compress.py", 1, model, p.tokenizer()
    )
    data = collect(obj, model)
    params = torch.zeros((36, 8, 256, 256), device="cuda", requires_grad=True)
    opt = torch.optim.Adam([params], lr=0.010, betas=(0.85, 0.98))
    rng = random.Random(109013611 + p.idx)
    order = [(i, j) for i in range(len(data)) for j in range(6)]
    output = root / os.environ["SLURM_ARRAY_JOB_ID"]
    output.mkdir(exist_ok=True, parents=True)
    for epoch in range(4):
        losses = []
        rng.shuffle(order)
        for i, j in order:
            opt.zero_grad(set_to_none=True)
            parts, layers, probes = data[i]
            prompt, answer, target = probes[j]
            seq = torch.tensor([prompt + answer[:-1]], device="cuda")
            scaled = cross_adjust(parts, layers, params * (0.27 / 16))
            cache = DynamicCache.from_legacy_cache([pair[:2] for pair in scaled])
            with torch.nn.attention.sdpa_kernel(torch.nn.attention.SDPBackend.MATH):
                y = model(
                    input_ids=seq,
                    past_key_values=cache,
                    use_cache=True,
                    logits_to_keep=len(answer),
                )
                lp = y.logits[0].float().log_softmax(-1)
                kl = (target.exp() * (target - lp)).sum(-1)
                loss = 0.65 * kl.mean() + 0.35 * kl[:4].mean()
            loss.backward()
            with torch.no_grad():
                g = params.grad
                assert g.isfinite().all()
                g /= g.norm().clamp_min(1.0e-7)
                g += 0.00017 * params
                opt.step()
                losses.append(float(loss))
            del scaled, cache, y, lp
        print(
            "epoch",
            epoch,
            sum(losses) / len(losses),
            torch.cuda.max_memory_allocated() / 2**30,
        )
    torch.save((params.detach() * (0.27 / 16)).cpu().half(), output / f"{p.idx}.pt")


@torch.no_grad()
def reduce_rank(job):
    w = torch.zeros((36, 8, 256, 256), device="cuda")
    for i in range(16):
        w.add_(
            torch.load(root / job / f"{i}.pt", weights_only=True).cuda().float() / 16
        )
    u, d, vt = torch.linalg.svd(w, full_matrices=False)
    # 24 components fit in two half-precision factors with the unchanged submission assets.
    r = 24
    scale = d[:, :, :r].sqrt()
    a = u[:, :, :, :r] * scale[:, :, None, :]
    b = vt[:, :, :r] * scale[:, :, :, None]
    print("energy", float(d[:, :, :r].square().sum() / d.square().sum()))
    out = root / os.environ["SLURM_ARRAY_JOB_ID"]
    out.mkdir(exist_ok=True, parents=True)
    torch.save(
        {
            "cross_left": a.cpu().half().contiguous(),
            "cross_right": b.cpu().half().contiguous(),
        },
        out / "cross.pt",
    )


if __name__ == "__main__":
    if sys.argv[1] == "prepare":
        train()
    else:
        reduce_rank(sys.argv[1])
