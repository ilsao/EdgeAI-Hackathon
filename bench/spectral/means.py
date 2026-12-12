"""Estimate missing corrections from better-measured occurrences in the same article."""

import zlib
from types import MethodType

import numpy as np
import torch
from precision import rotary


def vote(layers, base, mask, labels, alpha):
    labels = labels.long().cuda()
    n = len(labels)
    size = int(labels.max()) + 1
    pos = torch.arange(n, device="cuda")
    heads = labels[None] + size * torch.arange(8, device="cuda")[:, None]
    for i, ((k, v, _), (k0, v0, _m)) in enumerate(zip(layers, base, strict=True)):
        active = mask[i]
        y = heads[active]
        idx = pos[None].expand(8, -1)[active]
        change = rotary(k[0, active].float() - k0[0, active].float(), idx, True)
        diff = torch.cat([change, v[0, active].float() - v0[0, active].float()], 1)
        sums = torch.zeros(8 * size, 256, device="cuda").index_add_(0, y, diff)
        norm = torch.zeros(8 * size, device="cuda").index_add_(
            0, y, torch.ones_like(y, dtype=torch.float)
        )
        adjust = (sums / (norm[:, None] + 3)) * alpha
        a, b = adjust[heads].chunk(2, -1)
        apply = ~active
        apply[:, :4] = apply[:, -4:] = False
        k[0].add_(rotary(a, pos) * apply[:, :, None])
        v[0].add_(b * apply[:, :, None])
    return layers


def attach(obj, alpha):
    encode, decode = obj.compress, obj.decompress

    def compress(self, kv, queries, info):
        x = torch.as_tensor(info["input_ids"]).reshape(-1)
        _, labels = torch.unique(x, return_inverse=True)
        return encode(kv, queries, info), labels.short().cpu()

    def decompress(self, packet):
        payload, labels = packet
        blob, side = payload
        n = len(labels)
        mask = (
            torch.from_numpy(
                np.unpackbits(
                    np.frombuffer(zlib.decompress(blob[3].numpy()), dtype=np.uint8)
                )
            )
            .view(36, 8, n)
            .cuda()
            .bool()
        )
        bits = torch.frombuffer(
            bytearray(zlib.compress(bytes(36 * n))), dtype=torch.uint8
        )
        empty = ([[0] * 8 for _ in range(36)], blob[1], blob[2], bits, *blob[4:])
        return vote(decode(payload), decode((empty, side)), mask, labels, float(alpha))

    obj.compress = MethodType(compress, obj)
    obj.decompress = MethodType(decompress, obj)
