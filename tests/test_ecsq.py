"""ECSQ streams (k_codec=qw, v_codec=ecsq): rANS roundtrip for the large alphabets,
and _ecsq_put -> _ecsq_get reproduces the quantizer exactly (incl. clamping)."""
import os, sys, types, torch
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import compress as C


def test_coder_large_alphabet():
    g = torch.Generator(device="cuda").manual_seed(1)
    for A in (32, 64, 128):
        for N in (1, 2049, 300_000):
            ctx = torch.randint(0, 16, (N,), device="cuda", generator=g, dtype=torch.int32)
            z = torch.randn(N, device="cuda", generator=g) * (0.2 + ctx.float() * 2)
            sym = (z + A // 2).round().clamp(0, A - 1).to(torch.uint8)
            parts = []
            C.ans_encode(sym, ctx, 16, A, parts)
            buf = torch.cat(parts)
            rd = C._Reader(buf)
            assert torch.equal(C.ans_decode(rd, ctx, 16, A, N), sym), (A, N)
            assert rd.off == buf.numel()
    print("large-alphabet coder ok")


def test_ecsq_roundtrip():
    g = torch.Generator(device="cuda").manual_seed(2)
    for A in (32, 128):
        for counts in ((0, 5, 1000, 3, 7000, 1, 64, 300), (4000,) * 8):
            hidx = torch.cat([torch.full((c,), h, dtype=torch.long, device="cuda")
                              for h, c in enumerate(counts)])
            n = hidx.numel()
            scale = torch.rand(C.N_KV, C.HD, device="cuda", generator=g) * 5 + 0.01
            y = torch.randn(n, C.HD, device="cuda", generator=g) * scale[hidx] * 3
            y[::97] *= 40                                  # outliers -> clamping
            mu = C._hmean(y, hidx)
            step = scale * 0.5
            for noclip in (False, True):
                me = types.SimpleNamespace(cfg={"ecsq_noclip": noclip})
                parts = [torch.tensor([7], dtype=torch.uint8, device="cuda")]
                C.KVCompressor._ecsq_put(me, y, hidx, mu, step, A, parts)
                buf = torch.cat(parts)
                rd = C._Reader(buf); rd.take(1)
                out = C.KVCompressor._ecsq_get(None, rd, hidx, A)
                assert rd.off == buf.numel()
                mu16 = mu.half().float()
                st = step
                if noclip:
                    dev = (y - mu16[hidx]).abs()
                    amax = torch.zeros(C.N_KV, C.HD, device="cuda").scatter_reduce_(
                        0, hidx[:, None].expand_as(dev), dev, "amax")
                    st = torch.maximum(step, amax / (A // 2 - 1) * 1.01)
                st16 = st.clamp_min(1e-6).half().float()
                q = torch.round((y - mu16[hidx]) / st16[hidx])
                if noclip:
                    assert int(q.abs().max()) <= A // 2 - 1, "noclip must not clamp"
                q = q.clamp(-(A // 2), A // 2 - 1)
                ref = q * st16[hidx] + mu16[hidx]
                assert torch.equal(out, ref), (A, counts, noclip)
                if noclip:
                    assert (out - y).abs().max() <= st16.max() * 0.51 + 1e-3
    print("ecsq roundtrip ok")


if __name__ == "__main__":
    test_coder_large_alphabet()
    test_ecsq_roundtrip()
    print("ALL OK")
