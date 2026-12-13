"""Lossless container for tensor fields. No Python object deserialization is required."""

import io
import zlib

import torch


def flatten_fields(packet):
    # Store the sorted head list by its 288 multiplicities. Each is at most eight.
    wire, block, direct, *extra = packet
    counts = torch.tensor(wire[0], dtype=torch.int16)
    wire = (counts, *wire[1:])
    if not direct and block is not None:
        heads, off, (bits, scales) = block
        mult = torch.bincount(heads.long(), minlength=288).byte()
        # Split half precision exponent/sign and lower bytes.
        params = torch.cat((off.flatten(), scales.flatten())).view(torch.uint8)
        planes = params.view(-1, 2).T.contiguous().numpy().tobytes()
        scratch = zlib.compress(planes, 1)
        if len(scratch) < len(planes):
            params = torch.frombuffer(bytearray(scratch), dtype=torch.uint8)
            compressed = True
        else:
            compressed = False
        block = (mult, compressed, params, bits)
    # A common byte vector reduces the storage records and alignment in torch.save.
    parts = []

    def emit(x):
        if isinstance(x, torch.Tensor):
            assert x.device.type == "cpu"
            dtype = field_dtypes().index(x.dtype)
            parts.append(x.contiguous().reshape(-1).view(torch.uint8))
            return (None, dtype, tuple(x.shape), x.nbytes)
        if isinstance(x, (tuple, list)):
            return type(x)(emit(y) for y in x)
        return x

    spec = emit((wire, block, *extra))
    return spec, torch.cat(parts), direct


def field_dtypes():
    return (
        torch.uint8,
        torch.int8,
        torch.int16,
        torch.int32,
        torch.int64,
        torch.float16,
        torch.float32,
        torch.bool,
        torch.bfloat16,
        torch.float64,
    )


def expand_fields(packed):
    spec, buf, direct = packed
    buf = buf.cpu()
    start = 0

    def get(x):
        nonlocal start
        if (
            isinstance(x, tuple)
            and len(x) == 4
            and x[0] is None
            and isinstance(x[2], tuple)
            and type(x[3]) is int
        ):
            _, kind, shape, count = x
            start += count
            return (
                buf[start - count : start]
                .clone()
                .view(field_dtypes()[kind])
                .view(shape)
            )
        if isinstance(x, (tuple, list)):
            return type(x)(get(y) for y in x)
        return x

    wire, block, *extra = get(spec)
    assert start == buf.numel()
    wire = (wire[0].tolist(), *wire[1:])
    if not direct and block is not None:
        mult, compressed, params, bits = block
        h = torch.repeat_interleave(torch.arange(288, dtype=torch.int16), mult.long())
        if compressed:
            raw = zlib.decompress(params.numpy())
            params = (
                torch.frombuffer(bytearray(raw), dtype=torch.uint8)
                .view(2, -1)
                .T.contiguous()
            )
        flat = params.flatten().view(torch.float16)
        block = (
            h,
            flat[: len(h)].view(len(h), 1),
            (bits, flat[len(h) :].view(len(h), 2, 1)),
        )
    return (wire, block, direct, *extra)


def verify_pack(packet):
    from trial176 import equal

    b = io.BytesIO()
    torch.save(flatten_fields(packet), b)
    sz = b.tell()
    b.seek(0)
    obj = torch.load(b, weights_only=True, map_location="cpu")
    result = expand_fields(obj)
    assert equal(result, packet)
    return result, sz
