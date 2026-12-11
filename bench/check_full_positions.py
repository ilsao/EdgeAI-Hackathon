"""Verify full-position codecs against the frozen recipes with every index selected."""
import io

import torch

from common import ROOT
from evaluate import codec


@torch.inference_mode()
def main():
    torch.manual_seed(42)
    for name in ("kitty", "mixkvq"):
        base = codec(ROOT / f"calibration_variants/D_{name}/compress.py", 1, None, None)
        full = codec(ROOT / f"diagnostic_submissions/full_{name}/compress.py", 1, None, None)
        # The previous selector uses calibrated layer budgets, so pin every layer to S.
        base.budgets = lambda length: [length] * 36
        for length in (7, 8, 9, 72, 73, 193):
            def rand(heads, tokens):
                return torch.randn((1, heads, tokens, 128), dtype=torch.bfloat16, device="cuda")
            kv = [(rand(8, length), rand(8, length)) for _ in range(36)]
            q = [rand(32, min(length, 32)) for _ in kv]
            ref = base.decompress(base.compress(kv, q, {}))
            buf = io.BytesIO()
            torch.save(full.compress(kv, q, {}), buf)
            buf.seek(0)
            other = codec(ROOT / f"diagnostic_submissions/full_{name}/compress.py", 1, None, None)
            decoded = other.decompress(torch.load(buf, weights_only=True))
            for pair, expected, orig in zip(decoded, ref, kv, strict=True):
                for t, r, x in zip(pair, expected, orig, strict=True):
                    assert torch.equal(t, r) and torch.equal(t[:, :, -8:], x[:, :, -8:])
    print("Both packed codecs match the full-index reference bit for bit.", flush=True)


if __name__ == "__main__":
    main()
