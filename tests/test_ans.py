"""rANS: exact roundtrip for many sizes / alphabets / context counts, size close
to the empirical entropy, and compress->decompress identical with and without
entropy coding."""
import io, math, os, sys, torch
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import compress as C


def entropy_bits(sym, ctx, nctx, A):
    cnt = torch.bincount(ctx.long() * A + sym.long(), minlength=nctx * A).view(nctx, A).double()
    p = cnt / cnt.sum(1, keepdim=True).clamp_min(1)
    return float(-(cnt * torch.where(cnt > 0, p.log2(), torch.zeros_like(p))).sum())


def test_coder():
    g = torch.Generator(device="cuda").manual_seed(0)
    for N in (0, 1, 5, 2047, 2048, 2049, 100_000, 3_000_000):
        for A in (2, 4, 16):
            for nctx in (1, 8, 1024):
                # skewed, context-dependent distribution
                ctx = torch.randint(0, nctx, (N,), device="cuda", generator=g, dtype=torch.int32)
                z = torch.randn(N, device="cuda", generator=g) * (0.3 + (ctx % 7).float() * 0.4)
                sym = (z + A / 2).round().clamp(0, A - 1).to(torch.uint8)
                if N > 10 and A == 16:
                    sym[: N // 3] = 7          # a run of one symbol
                parts = [torch.tensor([255], dtype=torch.uint8, device="cuda")]  # odd offset
                C.ans_encode(sym, ctx, nctx, A, parts)
                buf = torch.cat(parts)
                rd = C._Reader(buf); rd.take(1)
                out = C.ans_decode(rd, ctx, nctx, A, N)
                assert rd.off == buf.numel(), (N, A, nctx, rd.off, buf.numel())
                assert torch.equal(out, sym), (N, A, nctx)
                if N >= 100_000:
                    H = entropy_bits(sym, ctx, nctx, A) / 8
                    table = nctx * A * 2
                    payload = buf.numel() - 1 - table
                    print(f"N={N:8d} A={A:2d} nctx={nctx:5d}: payload {payload} B, entropy {H:.0f} B "
                          f"(+{100 * (payload / max(H, 1) - 1):.2f}%), table {table} B")
                    assert payload <= H * 1.02 + 64 * ((N + C.ANS_B - 1) // C.ANS_B) + 64
    print("coder ok")


class Cfg: rope_theta = 1e6; head_dim = 128
class M: config = Cfg()


def test_end_to_end(S=3001):
    outs, sizes = {}, {}
    for ent, actx in ((False, "head"), (True, "head"), (True, "channel")):
        C.CONFIG.update({"chunk": 1, "keep_after": 0, "budget": 0.1, "min_keep": 16, "tail": 64,
                         "share_heads": True, "scorer": "snapkv", "layer_budget": "uniform",
                         "codec": "minmax", "k_bits": 4, "v_bits": 2, "entropy": ent, "ans_ctx": actx})
        g = torch.Generator(device="cuda").manual_seed(3)
        kv, qs = [], []
        for _ in range(36):
            k = torch.randn(1, 8, S, 128, device="cuda", generator=g) * torch.linspace(0.2, 3, 128, device="cuda")
            v = torch.randn(1, 8, S, 128, device="cuda", generator=g)
            kv.append((k.bfloat16(), v.bfloat16()))
            qs.append(torch.randn(1, 32, 64, 128, device="cuda", generator=g).bfloat16())
        comp = C.KVCompressor(M(), None)
        obj = comp.compress(kv, qs, {"context_length": S, "query_window": 64})
        buf = io.BytesIO(); torch.save(obj, buf); buf.seek(0)
        sizes[(ent, actx)] = buf.getbuffer().nbytes
        outs[(ent, actx)] = C.KVCompressor(M(), None).decompress(torch.load(buf))
    ref = outs[(False, "head")]
    for key, o in outs.items():
        for li in range(36):
            for a, b in zip(o[li], ref[li]):
                assert torch.equal(a, b), (key, li)
    print("end-to-end identical; sizes:", {f"{k[0]}/{k[1]}": v for k, v in sizes.items()})


if __name__ == "__main__":
    test_coder()
    test_end_to_end()
    print("all ans tests ok")
