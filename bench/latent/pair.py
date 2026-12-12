"""Joint Fisher-weighted transform experiment, only used in the independent synthetic harness."""

import zlib
from types import MethodType

import numpy as np
import torch


def attach(obj, load):
    obj.params = {k: obj.params[k] for k in ("sensitivity", "delta", "factor")}
    for key in ("basis", "metric", "book", "mean", "scale"):
        obj.params[key] = load(key)
    obj.params["inverse"] = torch.linalg.inv(obj.params["basis"].float()).half()
    obj.pack = MethodType(pack, obj)
    obj.restore = MethodType(restore, obj)


def decode_pair(obj, layer, h, codes):
    book = obj.params["book"][layer, h]
    v = (
        book[torch.arange(24, device="cuda")[None], codes.long()]
        .transpose(1, 2)
        .flatten(1)
    )
    z = torch.nn.functional.pad(v.float(), (0, 16)) * obj.params["scale"][layer, h]
    return (z @ obj.params["inverse"][layer, h].float()).chunk(2, -1)


def pair_codes(obj, layer, h, x):
    book = obj.params["book"][layer, h].float()
    z = (x @ obj.params["basis"][layer, h].float()) / obj.params["scale"][layer, h]
    penalty = book.square().sum(-1)[:, None]
    chunks = []
    for block in z[:, :240].split(1024):
        q = block.reshape(-1, 10, 24).permute(2, 0, 1)
        chunks.append((2 * (q @ book.transpose(1, 2)) - penalty).argmax(-1).T.byte())
    return torch.cat(chunks)


def rotary(x, positions, inverse=False):
    freq = positions.float()[:, None] * 1000000 ** (
        -torch.arange(0, 128, 2, device=x.device) / 128
    )
    co, si = freq.cos(), freq.sin()
    if inverse:
        si = -si
    a, b = x.float().chunk(2, -1)
    return torch.cat((a * co - b * si, b * co + a * si), -1)


def pack(self, kv, scores, ratio):
    mask = self.select(scores, ratio)
    counts = mask.sum(-1).tolist()
    edges = []
    fields = [[], [], [], []]
    for layer, pair in enumerate(kv):
        edges.append(
            torch.stack([torch.cat((x[0, :, :4], x[0, :, -4:]), 1) for x in pair])
        )
        for h, count in enumerate(counts[layer]):
            if not count:
                continue
            pos = mask[layer, h].nonzero().flatten()
            x = rotary(pair[0][0, h, pos], pos, True) - self.params["mean"][layer, h]
            y = pair[1][0, h, pos].float() - self.params["mean"][layer, h + 8]
            code = pair_codes(self, layer, h, torch.cat([x, y], -1))
            fields[0].append(code[:, :12])
            fields[1].append(code[:, 12:])
            for j, (original, recon) in enumerate(
                zip((x, y), decode_pair(self, layer, h, code))
            ):
                a = self.params["metric"][layer, h + 8 * j].float()
                gain = (original @ a).norm(dim=-1) / (recon @ a).norm(dim=-1).clamp_min(
                    1e-6
                )
                fields[2 + j].append((gain * 96).round().clamp(1, 255).byte())
    edges = torch.stack(edges).float()
    step = (edges.abs().amax(-1, keepdim=True).clamp_min(1e-5) / 127).half()
    codes = (edges / step).round().clamp(-127, 127).to(torch.int8)
    bits = np.packbits(mask.cpu().numpy())
    packed = torch.frombuffer(bytearray(zlib.compress(bits, 1)), dtype=torch.uint8)
    return (
        counts,
        codes.cpu(),
        step.cpu(),
        packed,
        *(torch.cat(xs).cpu() for xs in fields),
    )


def restore(self, compressed):
    counts, codes, step, packed, *streams = compressed
    edges = (codes.cuda().float() * step.cuda()).bfloat16()
    bits = np.frombuffer(zlib.decompress(packed.cpu().numpy()), dtype=np.uint8)
    mask = torch.from_numpy(np.unpackbits(bits).reshape(288, -1)).cuda()
    positions = mask.nonzero()[:, 1]
    kc, vc, kg, vg = [t.cuda() for t in streams]
    offset = 0
    result = []
    for layer, sizes in enumerate(counts):
        width = max(sizes) + 8
        out = edges.new_zeros((2, 1, 8, width, 128))
        out[:, 0, :, :4] = edges[layer, :, :, :4]
        for h, n in enumerate(sizes):
            out[:, 0, h, n + 4 : n + 8] = edges[layer, :, h, 4:]
            if n == 0:
                continue
            sl = slice(offset, offset + n)
            codes = torch.cat((kc[sl], vc[sl]), -1)
            for j, (x, gains) in enumerate(
                zip(decode_pair(self, layer, h, codes), (kg, vg))
            ):
                idx = h + 8 * j
                x = x * (gains[sl, None].float() / 96)
                x += self.params["mean"][layer, idx]
                if j == 0:
                    x = rotary(x, positions[sl])
                out[j, 0, h, 4 : 4 + n] = x.bfloat16()
            offset += n
        valid = (
            torch.arange(width, device=out.device)[None]
            < torch.tensor(sizes, device=out.device)[:, None] + 8
        )
        result.append((out[0], out[1], valid[None]))
    assert offset == positions.numel()
    return result
