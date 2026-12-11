from pathlib import Path

import torch
import torch.nn.functional as F


def select_positions(key, query, heads, count):
    length = key.shape[2]
    recent = min(length, 8)
    tail = torch.arange(length - recent, length, device=key.device)
    groups = key.shape[1]
    if count <= recent:
        return tail[-count:].expand(1, groups, -1)
    window = query.shape[2]
    query_groups = query.shape[1] // key.shape[1]
    # Each KV head serves four query heads. Give D's calibrated heads
    # additional weight, retaining a signal even for unrepresented groups.
    q = query.reshape(1, groups, query_groups, window, key.shape[-1])
    logits = q @ key.unsqueeze(2).transpose(-1, -2)
    weight = torch.ones(query.shape[1], device=key.device)
    weight[heads] = 4
    weight = weight.reshape(1, groups, query_groups, 1)
    logits = logits.float() * (key.shape[-1] ** -0.5)
    mask = torch.ones(window, window, dtype=torch.bool, device=key.device).triu(1)
    logits[..., -window:].masked_fill_(mask, -torch.inf)
    score = (logits.softmax(-1)[..., :-recent].sum(-2) * weight).sum(2)
    score = F.avg_pool1d(score, 5, stride=1, padding=2)
    prefix = score.topk(count - recent).indices.sort().values
    return torch.cat((prefix, tail.expand(1, groups, -1)), dim=-1)


class KVCompressor:
    query_window = 32
    exact_tail = 8
    fraction = 0.05

    def __init__(self, model, tokenizer):
        assets = torch.load(
            Path(__file__).with_name("assets.pt"), map_location="cpu", weights_only=True
        )
        self.heads = assets["heads"].tolist()
        self.weights = assets["weights"].tolist()

    def budgets(self, length):
        floor = min(length, self.exact_tail)
        target = max(
            round(len(self.weights) * length * self.fraction), len(self.weights) * floor
        )
        extra = target - len(self.weights) * floor
        # Calibration weights are bounded to [0.5, 2] before normalization.
        raw = [extra * w / sum(self.weights) for w in self.weights]
        counts = [floor + int(x) for x in raw]
        order = sorted(
            range(len(raw)), key=lambda i: raw[i] - int(raw[i]), reverse=True
        )
        for i in order[: target - sum(counts)]:
            counts[i] += 1
        return counts

    def compress(self, kv, queries, info):
        result = []
        for (key, value), query, heads, count in zip(
            kv, queries, self.heads, self.budgets(kv[0][0].shape[2]), strict=True
        ):
            pos = select_positions(key, query[:, :, -32:], heads, count)
            idx = pos.unsqueeze(-1).expand(-1, -1, -1, key.shape[-1])
            result.append((key.gather(2, idx), value.gather(2, idx)))
        return result

    def decompress(self, compressed):
        return list(compressed)
