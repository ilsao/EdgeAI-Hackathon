"""compress -> torch.save/load -> decompress with bf16 storage must return
exactly the selected rows (K up to RoPE round-off), for several chunk sizes."""
import io, os, sys, torch
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import compress as C


class Cfg: rope_theta = 1e6; head_dim = 128
class M: config = Cfg()


def rope(x, pos, comp):
    cos, sin = comp._cos_sin(pos)
    return x * cos + C._rot_half(x) * sin


def run(chunk, S=1003, after=16, **extra):
    C.CONFIG.update({"chunk": chunk, "keep_after": after, "k_bits": 16, "v_bits": 16,
                     "budget": 0.1, "min_keep": 16, "tail": 64, "share_heads": False,
                     "scorer": "snapkv", "layer_budget": "uniform"})
    C.CONFIG.update(extra)
    comp = C.KVCompressor(M(), None)
    g = torch.Generator(device="cuda").manual_seed(chunk)
    pos = torch.arange(S, device="cuda")
    kv, qs = [], []
    for _ in range(36):
        k = torch.randn(8, S, 128, device="cuda", generator=g)
        k = rope(k.reshape(-1, 128), pos[None, :].expand(8, S).reshape(-1), comp).view(8, S, 128)
        v = torch.randn(8, S, 128, device="cuda", generator=g)
        kv.append((k[None].bfloat16(), v[None].bfloat16()))
        qs.append(torch.randn(1, 32, 64, 128, device="cuda", generator=g).bfloat16())
    obj = comp.compress(kv, qs, {"context_length": S, "query_window": 64})
    buf = io.BytesIO(); torch.save(obj, buf); buf.seek(0)
    out = C.KVCompressor(M(), None).decompress(torch.load(buf))
    for li in (0, 17, 35):
        sel = comp._expand(comp._select(comp._scores(qs[li], kv[li][0]), S), S)
        K, V, Mk = out[li]
        for h in range(8):
            idx = sel[h].nonzero()[:, 0]
            assert int(Mk[0, h].sum()) == idx.numel()
            got_v = V[0, h][Mk[0, h]]
            exact = C.CONFIG["k_bits"] >= 16
            if exact:
                assert torch.equal(got_v, kv[li][1][0, h, idx]), (chunk, li, h)
            else:
                assert (got_v.float() - kv[li][1][0, h, idx].float()).abs().max() < 1.0
            err = (K[0, h][Mk[0, h]].float() - kv[li][0][0, h, idx].float()).abs().max()
            assert err < (0.05 if exact else 1.5), (chunk, li, h, float(err))
            if chunk > 1:  # whole chunks only
                ch = idx // chunk
                assert all(int((ch == c).sum()) == min(chunk, S - int(c) * chunk) for c in ch.unique())
        tail = C.CONFIG["tail"]
        assert bool(sel[:, :8].all()) and bool(sel[:, -tail:].all())  # sink + tail kept
        assert bool(Mk[0].any(-1).all())                              # no empty head
    print(f"chunk={chunk} {extra}: ok, bytes={buf.getbuffer().nbytes}")


if __name__ == "__main__":
    for ch in (1, 8, 16):
        run(ch)
        run(ch, budget=0.01, tail=256, min_keep=8)   # forced tokens exceed the budget
        run(ch, share_heads=True)                    # 1-row bitmap -> odd byte offsets
        run(ch, share_heads=True, k_bits=4, v_bits=4, S=1001)
