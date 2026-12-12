"""Lossless byte-stream coding with byte-counted space for optional corrections."""

import io
import zlib

import torch


def archive_size(packet):
    stream = io.BytesIO()
    torch.save(packet, stream)
    return stream.tell()


def pack_bytes(x):
    plain = x.contiguous().numpy().tobytes()
    h = zlib.compressobj(1, zlib.DEFLATED, 15, 8, zlib.Z_HUFFMAN_ONLY)
    data = h.compress(plain) + h.flush()
    if len(data) >= len(plain):
        return False, x
    return True, torch.frombuffer(bytearray(data), dtype=torch.uint8)


def unpack_bytes(pair, dtype, shape):
    coded, x = pair
    if not coded:
        return x
    return torch.frombuffer(bytearray(zlib.decompress(x.numpy())), dtype=dtype).view(
        shape
    )


def pack_wire(packet):
    (((counts, edge, s, mask, k, v, g), (code, step)), (idx, detail, scale)), offset = (
        packet
    )
    gaps = torch.cat([idx[:1], idx[1:] - idx[:-1]])
    index = torch.frombuffer(
        bytearray(zlib.compress(gaps.numpy(), 1)), dtype=torch.uint8
    )
    fields = (counts, pack_bytes(edge), s, mask, k, v, g)
    return (
        (fields, (pack_bytes(code), step)),
        (index, pack_bytes(detail), scale),
    ), offset


def unpack_wire(wire):
    (((counts, e, s, mask, k, v, g), (code, step)), (index, d, scale)), offset = wire
    edge = unpack_bytes(e, torch.int8, (36, 2, 8, 8, 128))
    code = unpack_bytes(code, torch.uint8, (-1, 128))
    idx = torch.frombuffer(
        bytearray(zlib.decompress(index.numpy())), dtype=torch.int32
    ).cumsum(0, dtype=torch.int32)
    detail = unpack_bytes(d, torch.uint8, (-1, 2, 4, 16))
    fields = (counts, edge, s, mask, k, v, g)
    return ((fields, (code, step)), (idx, detail, scale)), offset


def capacity(wire, n):
    # 2 bytes index, 64 data bytes, 4x fp16 scales per correction.
    return max(
        0,
        min(48, (147456 * n * 100 // 17605 - archive_size(wire) - 4096) // (288 * 74)),
    )


def encode_delta(idx, x):
    x = x.reshape(*idx.shape, 4, 32)
    scale = (x.abs().amax(-1, True).clamp_min(1.0e-5) / 7).half()
    val = ((x / scale).round().clamp(-7, 7) + 7).byte()
    return idx.short().cpu(), (val[..., ::2] + 16 * val[..., 1::2]).cpu(), scale.cpu()


def add_delta(layers, block, alpha=1.0):
    if block is not None:
        idx, data, scale = block
        idx = idx.cuda().long()
        data = data.cuda()
        q = torch.stack([data % 16, data // 16], -1).flatten(-2)
        delta = ((q.float() - 7) * scale.cuda()).flatten(-2)
        h = torch.arange(8, device=delta.device)[:, None]
        for i, (_, v, _) in enumerate(layers):
            item = v[0, h, idx[i]].float() + alpha * delta[i]
            v[0, h, idx[i]] = item.bfloat16()
    return layers
