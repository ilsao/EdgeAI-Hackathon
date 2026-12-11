import os, sys, torch
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import compress as C

def test_pack_roundtrip():
    g = torch.Generator().manual_seed(0)
    for bits in (1, 2, 4, 8):
        for n in (8, 64, 1024, 4096 * 3):
            x = torch.randint(0, 1 << bits, (n,), generator=g).to(torch.uint8)
            p = C.pack_bits(x, bits)
            assert p.numel() == n * bits // 8
            assert torch.equal(C.unpack_bits(p, bits, n), x)

def test_rope_inverse():
    class Cfg: rope_theta = 1e6; head_dim = 128
    class M: config = Cfg()
    comp = C.KVCompressor(M(), None)
    pos = torch.arange(0, 16000, 37, device="cuda")
    k = torch.randn(pos.numel(), 128, device="cuda")
    cos, sin = comp._cos_sin(pos)
    r = k * cos + C._rot_half(k) * sin
    back = r * cos - C._rot_half(r) * sin
    assert (back - k).abs().max() < 1e-4

if __name__ == "__main__":
    test_pack_roundtrip(); test_rope_inverse(); print("ok")
