from pathlib import Path

import torch
import torch.nn.functional as F


class KVCompressor:
    query_window = 8
    fraction = 0.05

    def __init__(self, model, tokenizer):
        assets = torch.load(
            Path(__file__).with_name("assets.pt"), map_location="cpu", weights_only=True
        )
        self.heads = assets["heads"].tolist()
        self.weights = assets["weights"].tolist()

    def budgets(self, length):
        floor = min(length, self.query_window)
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

    @staticmethod
    def positions(key, query, heads, count):
        length = key.shape[2]
        window = min(query.shape[2], 8)
        tail = torch.arange(length - window, length, device=key.device)
        if count <= window:
            return tail[-count:]
        h = torch.tensor(heads, device=key.device)
        q = query[:, h, -window:]
        k = key[:, h // (query.shape[1] // key.shape[1])]
        logits = (q @ k.transpose(-1, -2)).float() * (key.shape[-1] ** -0.5)
        logits[..., -window:].masked_fill_(
            torch.ones(window, window, device=key.device, dtype=torch.bool).triu(1),
            -torch.inf,
        )
        score = logits.softmax(-1)[..., :-window].sum(2)
        score = F.avg_pool1d(score, 5, stride=1, padding=2).mean(1).flatten()
        prefix = score.topk(count - window).indices.sort().values
        return torch.cat((prefix, tail))

    def encode_layer(self, k, v):
        return k, v

    @torch.no_grad()
    def compress(self, kv, queries, info):
        layers = []
        for (k, v), q, heads, count in zip(
            kv, queries, self.heads, self.budgets(kv[0][0].shape[2]), strict=True
        ):
            indices = self.positions(k, q, heads, count)
            layers.append(
                self.encode_layer(
                    k.index_select(2, indices), v.index_select(2, indices)
                )
            )
        return layers

    def decompress(self, compressed):
        return compressed
