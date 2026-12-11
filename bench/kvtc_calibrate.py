"""Fit head-wise PCA and three byte-aware bit allocations on D's context prefixes."""
import random
from pathlib import Path

import numpy as np
import torch

from calibration_scale import passage
from common import WORK, load_model, prefill, tokenizer


def group_costs(z):
    # z = [K/V head, sampled token, component], using the actual fp16 affine side data.
    costs = {}
    for width in (1, 16, 64):
        group = z.unfold(-1, width, 1)
        lo = group.amin(-1, keepdim=True).half().float()
        hi = group.amax(-1, keepdim=True)
        costs[width, 0] = group.square().sum(-1).mean(1).cpu().numpy()
        for bits in (1, 2, 4, 8):
            levels = (1 << bits) - 1
            step = ((hi - lo) / levels).half().float()
            codes = ((group - lo) / step.clamp_min(1e-10)).round().clamp(0, levels)
            err = (codes * step + lo - group).square().sum(-1)
            costs[width, bits] = err.mean(1).cpu().numpy()
    return costs


def allocate(costs):
    heads, dim = costs[1, 0].shape
    budget = dim * 4
    dp = np.full((dim + 1, heads, budget + 1), np.inf)
    dp[0] = 0  # Capacity constraint, unused bits are allowed.
    choices = list(costs)
    back = np.zeros(dp.shape, dtype=np.uint8)
    for end in range(1, dim + 1):
        for choice, (w, b) in enumerate(choices):
            size = w * b + (32 if b else 0)
            if w > end or size > budget:
                continue
            dest = dp[end, :, size:]
            alt = dp[end-w, :, :budget+1-size] + costs[w, b][:, end-w, None]
            better = alt < dest
            np.copyto(dest, alt, where=better)
            np.copyto(back[end, :, size:], choice, where=better)
    layouts = {}
    for target in (1, 2, 4):
        layouts[target] = []
        for h in range(heads):
            pos, cap, groups = dim, target * dim, []
            while pos:
                w, b = choices[back[pos, h, cap]]
                groups.append((pos-w, w, b))
                pos -= w
                cap -= w*b + (32 if b else 0)
            assert cap >= 0
            layouts[target].append(groups[::-1])
    return layouts


@torch.inference_mode()
def main():
    model, tok = load_model(), tokenizer()
    sums = torch.zeros(36, 16, 128, dtype=torch.float64, device="cuda")
    cross = torch.zeros(36, 16, 128, 128, dtype=torch.float64, device="cuda")
    examples = [[] for _ in range(36)]
    total = 0
    inv = model.model.rotary_emb.inv_freq.detach().float()
    for lang, seed in (("en",42), ("zh",43)):
        rng = random.Random(seed)
        for i in range(96):
            text, _ = passage(rng, i, lang, 0)
            prefix = text.rsplit("\n", 1)[0]
            chat = tok.apply_chat_template([{"role":"user","content":prefix}], tokenize=False,
                                           add_generation_prompt=False, enable_thinking=False)
            chat = chat[:chat.index(prefix)+len(prefix)]
            ids = tok(chat, add_special_tokens=False, return_tensors="pt").input_ids.cuda()
            _, kv, _ = prefill(model, ids, window=1)
            pos = torch.linspace(4, ids.size(1)-129, 128, device="cuda").round().long()
            freq = pos.float()[:, None] * inv
            c, s = freq.cos(), freq.sin()
            for l, (k,v) in enumerate(kv):
                a,b = k[0,:,pos].float().chunk(2,-1)
                k0 = torch.cat((a*c+b*s,b*c-a*s),-1)
                x = torch.cat((k0, v[0,:,pos].float())).double()
                sums[l] += x.sum(1)
                cross[l] += x.transpose(1,2) @ x
                examples[l].append(x[:,i%32::32].half().cpu())
            total += len(pos)
        print("collected", lang, flush=True)
    mean = (sums / total).half()
    cov = cross/total - (sums/total).unsqueeze(-1) * (sums/total).unsqueeze(-2)
    bases, layouts = [], {b: [] for b in (1,2,4)}
    for l in range(36):
        _, basis = torch.linalg.eigh(cov[l])
        basis = basis.flip(-1).half()
        bases.append(basis.cpu())
        z = (torch.cat(examples[l],1).cuda().float()-mean[l,:,None].float()) @ basis.float()
        found = allocate(group_costs(z))
        for b in layouts:
            layouts[b].append(found[b])
    dest = WORK / "kvtc"
    dest.mkdir(exist_ok=True)
    torch.save(dict(mean=mean.cpu(), basis=torch.stack(bases), layouts=layouts,
                    inv_freq=inv.cpu()), dest/"calibration.pt.tmp")
    (dest/"calibration.pt.tmp").replace(dest/"calibration.pt")
    print("calibrated", total, "positions from 192 documents", flush=True)


if __name__ == "__main__":
    main()
