"""Learn channel-wise affine calibration for de-rotated key and value activations."""

import os
import random
import sys
import zlib
from pathlib import Path

import numpy as np
import torch
from transformers import DynamicCache

here = Path(__file__).resolve().parent
sys.path.insert(0, str(here.parent / "broad"))
from blend import rotary
from learn_adapter import inputs, p


def channel_parts(layers, mask):
    n = mask.size(-1)
    pos = torch.arange(n, device="cuda")
    for i, (k, v, _) in enumerate(layers):
        x = torch.cat((rotary(k[0], pos, True), v[0].float()))
        # Calculate the scale of typical deviations for each channel, irrespective of fidelity.
        std, mu = torch.std_mean(x[:, 4:-4], 1, keepdim=True)
        std = std.clamp_min(1.0e-7)
        z = ((x - mu) / std).clamp(-4, 4)
        yield x.bfloat16(), z.bfloat16(), std, mask[i].repeat(2, 1)


def channels(parts, layers, coefficients):
    n = layers[0][0].size(2)
    pos = torch.arange(n, device="cuda")
    out = []
    for i, (x, z, std, sel) in enumerate(parts):
        w = coefficients[i]
        offset, scale = w.unbind(1)
        u = sel[:, :, None]
        b = torch.where(u, offset[:, 1, None], offset[:, 0, None])
        a = torch.where(u, scale[:, 1, None], scale[:, 0, None])
        y = x + ((a * z + b) * std).bfloat16()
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


def mask_of(packet):
    raw = np.frombuffer(zlib.decompress(packet[0][3].numpy()), dtype=np.uint8)
    return torch.from_numpy(np.unpackbits(raw).reshape(36, 8, -1)).cuda().bool()


@torch.no_grad()
def collect(obj, model):
    data = []
    for i in p.examples:
        ids = torch.load(p.tmp / f"prefix{i}", weights_only=True)[None].cuda()
        n = ids.numel()
        _, kv, q = p.prefill(model, ids, 32)
        packet = obj.compress(kv, q, {"input_ids": ids, "context_length": n})
        layers = [tuple(t.clone() for t in pair) for pair in obj.decompress(packet)]
        parts = list(channel_parts(layers, mask_of(packet)))
        probes = []
        for j, request in enumerate(
            torch.load(p.tmp / f"queries{i}", weights_only=True)
        ):
            response = p.respond(model, kv, n, request, 32 if j < 3 else 16)
            probes.append(
                (request, response, p.logits(model, kv, n, request, response))
            )
        data.append((parts, layers, probes))
        del kv, q, packet
        print("calibration", i, n, torch.cuda.max_memory_allocated() / 2**30)
    return data


def run():
    inputs()
    model = p.load_model()
    model.requires_grad_(False)
    obj = p.codec(
        p.ROOT / "highrate/submissions/refined/compress.py", 1, model, p.tokenizer()
    )
    data = collect(obj, model)
    weights = torch.zeros(36, 16, 2, 2, 128, device="cuda", requires_grad=True)
    opt = torch.optim.Adam([weights], lr=0.017, betas=(0.85, 0.98))
    rng = random.Random(7784362 + p.idx)
    order = [(i, j) for i in range(len(data)) for j in range(6)]
    snapshots = []
    folder = p.WORK / "fixed" / os.environ["SLURM_ARRAY_JOB_ID"]
    folder.mkdir(exist_ok=True, parents=True)
    for epoch in range(4):
        losses = []
        rng.shuffle(order)
        for i, j in order:
            opt.zero_grad(set_to_none=True)
            parts, layers, probes = data[i]
            prompt, answer, target = probes[j]
            seq = torch.tensor([prompt + answer[:-1]], device="cuda")
            scaled = channels(parts, layers, 0.24 * weights.tanh())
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
                g = weights.grad
                assert g.isfinite().all()
                g /= g.norm().clamp_min(1.0e-7)
                g += 0.001 * weights
                opt.step()
                weights.clamp_(-2, 2)
                losses.append(float(loss))
            del y, lp, scaled, cache
        snapshots.append(0.24 * weights.detach().cpu().tanh())
        torch.save(torch.stack(snapshots), folder / f"{p.idx}.pt")
        print(
            "epoch",
            epoch,
            sum(losses) / len(losses),
            torch.cuda.max_memory_allocated() / 2**30,
        )


if __name__ == "__main__":
    run()
