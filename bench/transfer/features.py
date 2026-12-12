"""Offline diagnostics for signals that see the article only."""

import torch
import torch.nn.functional as F


def features(model, ids):
    h = model.model(input_ids=ids, use_cache=False).last_hidden_state[0]
    loss = []
    for i in range(0, h.size(0) - 1, 256):
        targets = ids[0, i + 1 : i + 257]
        logits = model.lm_head(h[i : i + len(targets)]).float()
        loss.append(F.cross_entropy(logits, targets, reduction="none"))
    entropy = F.pad(torch.cat(loss), (1, 0)).clamp_max(16)
    _, index, count = ids[0].unique(return_counts=True, return_inverse=True)
    rarity = (1 + count[index]).float().rsqrt()

    def smooth(x):
        return 0.55 * x + 0.45 * F.max_pool1d(x[None, None], 5, 1, 2)[0, 0]

    return {
        "surp": 1 + smooth(entropy),
        "rare": smooth(rarity),
        "blend": smooth((1 + entropy) * rarity),
    }


def apply(scores, feat, name):
    if name == "pool":
        return scores + 0.5 * F.max_pool1d(scores, 3, 1, 1)
    if name == "vote":
        return scores * scores.mean((0, 1)).clamp_min(1e-8).pow(0.5)
    key, power = name.split("_")
    return scores * feat[key].pow(float(power))
