from pathlib import Path

import torch
import torch.nn.functional as F


class _Selector:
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


class KVCompressor(_Selector):
    @staticmethod
    def pack(x):
        low = x.amin(-1, keepdim=True).half()
        step = ((x.amax(-1, keepdim=True).float() - low.float()) / 15).half()
        code = (
            ((x.float() - low.float()) / step.float().clamp_min(1e-10))
            .round()
            .clamp_(0, 15)
            .byte()
        )
        packed = code[..., ::2] | (code[..., 1::2] << 4)
        return packed, low, step

    @staticmethod
    def unpack(group):
        packed, low, step = group
        code = torch.stack((packed & 15, packed >> 4), -1).flatten(-2)
        return (low.float() + code.float() * step.float()).bfloat16()

    def encode_layer(self, k, v):
        n = max(k.shape[2] - self.query_window, 0)
        tail = (k[:, :, n:].clone(), v[:, :, n:].clone())
        if not n:
            return n, None, None, tail
        series = k[:, :, :n].transpose(2, 3)
        # Replicating the final value preserves min/max of the partial group.
        pad = (-n) % 64
        if pad:
            series = torch.cat(
                (series, series[..., -1:].expand(*series.shape[:-1], pad)), -1
            )
        packed, low, step = self.pack(series.unflatten(-1, (-1, 64)))
        # Store only the bytes containing real positions in the last group.
        key = (packed.flatten(-2)[..., : (n + 1) // 2].contiguous(), low, step)
        return n, key, self.pack(v[:, :, :n].unflatten(-1, (-1, 64))), tail

    def decompress(self, compressed):
        layers = []
        for n, key, value, tail in compressed:
            if not n:
                layers.append(tail)
                continue
            packed, low, step = key
            pad = (-packed.size(-1)) % 32
            packed = F.pad(packed, (0, pad)).unflatten(-1, (-1, 32))
            k = self.unpack((packed, low, step)).flatten(-2)[..., :n].transpose(2, 3)
            v = self.unpack(value).flatten(-2)
            layers.append((torch.cat((k, tail[0]), 2), torch.cat((v, tail[1]), 2)))
        return layers
