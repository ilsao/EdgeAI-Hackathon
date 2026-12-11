"""Validate factor encoding and full-retention equivalence before the Slurm array."""
import torch
from d2o_check import load
from papers_check import wire
from razor_factor_export import ARMS


@torch.inference_mode()
def main():
    torch.manual_seed(42)
    a, b, c, d = [load(name).KVCompressor(None, None) for name in ARMS]
    mix = load("razor_mixkvq").KVCompressor(None, None)
    assert a.retrieval == b.retrieval == c.retrieval == d.retrieval == mix.heads
    assert c.weights == d.weights and c.scoring_heads == d.scoring_heads
    for n in (7, 103, 4129):
        layers = 5
        kv = [tuple(torch.randn(1, 8, n, 128, device="cuda", dtype=torch.bfloat16)
                    for _ in range(2)) for _ in range(layers)]
        q = [torch.randn(1, 32, min(n, 32), 128, device="cuda", dtype=torch.bfloat16) for _ in kv]
        lengths = c.budgets(n, layers)
        assert lengths == d.budgets(n, layers)
        assert sum(lengths) == max(round(0.9*n*layers), layers*min(n, 8))
        assert all(min(n, 8) <= x <= n for x in lengths)
        selected = c.selected(kv, q, lengths)
        for cx, dx in zip(selected, d.selected(kv, q, lengths), strict=True):
            for k, v in zip(cx, dx, strict=True):
                assert torch.equal(k, v)
        for obj in (a, b, c, d):
            out = wire(obj, kv, q)
            chosen = selected if obj in (c, d) else kv
            for layer, (pair, output) in enumerate(zip(chosen, out, strict=True)):
                for x, y in zip(pair, output, strict=True):
                    assert x.shape == y.shape and y.isfinite().all()
                    assert torch.equal(x[:, :, -8:], y[:, :, -8:])
                    if obj is c:
                        continue
                    assert torch.equal(x[:, :, :4], y[:, :, :4])
                    end = x.size(2) - max(4000, x.size(2)//5)
                    for h, keep in enumerate(obj.retrieval[layer]):
                        if not keep and end > 4:
                            avg = x[0,h,4:end].float().mean(0).bfloat16()
                            assert torch.all(y[0,h,4:end] == avg)
                        elif x.size(2) >= 32:
                            assert torch.equal(y[0,h,:32], x[0,h,:32])
                    if n == 103 and obj in (a,b):
                        # The only factorized page is position 32:64.
                        actual = y[:, :, 32:64].float()
                        original = x[:, :, 32:64].float()
                        assert (actual-original).norm() < 0.85*original.norm()
        for obj, control in ((c, mix), (d, b)):
            obj.retention = 1.0
            actual = wire(obj, kv, q)
            expected = wire(control, kv, q)
            for pair, gold in zip(actual, expected, strict=True):
                for x, y in zip(pair, gold, strict=True):
                    assert torch.equal(x, y)
            obj.retention = 0.9
        print("passed length", n, lengths, flush=True)
    for n in (8, 4000, 8000, 16384):
        counts = c.budgets(n, 36)
        assert sum(counts) == max(round(.9*36*n), 36*min(8,n)) and max(counts) <= n
    print("Passed four cross-instance round trips, shared selection, factor boundaries and 100% controls.", flush=True)


if __name__ == "__main__":
    main()
