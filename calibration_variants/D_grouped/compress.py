import io
import zlib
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
    fraction = 0.055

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
        n = max(k.shape[2] - self.exact_tail, 0)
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

    def restore_layers(self, compressed):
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

    @torch.no_grad()
    def compress(self, kv, queries, info):
        layers = []
        for (k, v), q, heads, count in zip(
            kv, queries, self.heads, self.budgets(kv[0][0].shape[2]), strict=True
        ):
            pos = select_positions(k, q[:, :, -self.query_window :], heads, count)
            indices = pos.unsqueeze(-1).expand(1, k.shape[1], -1, k.shape[-1])
            layers.append(self.encode_layer(k.gather(2, indices), v.gather(2, indices)))
        buffer = io.BytesIO()
        torch.save(layers, buffer)
        data = bytearray(zlib.compress(buffer.getbuffer(), level=1))
        return torch.frombuffer(data, dtype=torch.uint8)

    def decompress(self, compressed):
        raw = zlib.decompress(memoryview(compressed.cpu().numpy()))
        layers = torch.load(io.BytesIO(raw), weights_only=True)
        return self.restore_layers(layers)
