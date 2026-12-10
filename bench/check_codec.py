"""Exercise the competition decoder with short sequences and partial INT4 groups."""

import torch
from common import ROOT
from evaluate import codec


def main():
    raw = codec(ROOT / "compress.py", 0.05, None, None)
    packed = codec(ROOT / "compresskv_kivi/compress.py", 0.05, None, None)
    torch.manual_seed(42)
    for length in (1, 8, 9, 71, 72, 73, 139):
        k = torch.randn(1, 8, length, 128, device="cuda", dtype=torch.bfloat16)
        v = torch.randn_like(k)
        v[:, 0] = 0.75
        restored = packed.decompress([packed.encode_layer(k, v)])[0]
        for src, decoded in zip((k, v), restored):
            assert decoded.shape == src.shape and decoded.dtype == src.dtype
            assert torch.equal(src[:, :, -8:], decoded[:, :, -8:])
            assert torch.isfinite(decoded).all()
            assert (src.float() - decoded.float()).abs().max() < 0.5
        assert torch.equal(v[:, 0], restored[1][:, 0])
    for length in (1, 4, 8, 128, 4096, 16384):
        assert raw.budgets(length) == packed.budgets(length)
        assert all(1 <= n <= length for n in raw.budgets(length))
    print("Exact tail, partial groups, constant values and layer budgets passed.")


if __name__ == "__main__":
    main()
