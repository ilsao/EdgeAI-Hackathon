"""Exact byte-budget sweep on D's 192 synthetic passages."""

import importlib.util
import io
import json
import os
import random
import sys

import torch
from calibration_scale import passage
from common import ROOT, WORK, load_model, prefill, prompt_ids, tokenizer
from evaluate import codec

PATH = ROOT / "calibration_variants/D_channels/compress.py"
spec = importlib.util.spec_from_file_location("channels", PATH)
channels = importlib.util.module_from_spec(spec)
spec.loader.exec_module(channels)
OUT = WORK / "channel_calibration"


def wire_size(tensor):
    buf = io.BytesIO()
    torch.save(tensor, buf)
    return buf.tell()


def options(method):
    for bf in [0] if method == "kitty" else range(0, 33, 2):
        for four in range(0, 129 - bf, 8):
            for vb in (2, 4):
                yield bf, four, vb


def check():
    for bits in (2, 4):
        codes = (torch.arange(64, device="cuda") % 2**bits).byte()
        assert torch.equal(
            channels.bits_unpack(channels.bits_pack(codes, bits), bits), codes
        )
    c = channels.KVCompressor(None, None)
    orig = codec(ROOT / "calibration_variants/D_grouped/compress.py", 0.05, None, None)
    sel = orig.compress.__wrapped__.__globals__["select_positions"]
    x = torch.randn(1, 8, 4096, 128, dtype=torch.bfloat16, device="cuda")
    q = torch.randn(1, 32, 32, 128, dtype=torch.bfloat16, device="cuda")
    assert c.budgets(4096) == orig.budgets(4096)
    for heads, count in zip(c.heads, c.budgets(4096), strict=True):
        assert torch.equal(
            channels.select_positions(x, q, heads, count), sel(x, q, heads, count)
        )
    for length in (1, 8, 9, 72, 73):
        x = torch.randn(1, 8, length, 128, dtype=torch.bfloat16, device="cuda")
        x[:, :, :, 0] = 0.75
        q = torch.randn(
            1, 32, min(32, length), 128, dtype=torch.bfloat16, device="cuda"
        )
        c = channels.KVCompressor(None, None)
        c.budgets = lambda n: [n] * 36
        selected = c.selected([(x, x)] * 36, [q] * 36)
        for method, bf, four in [("kitty", 0, 16), ("mix", 6, 38), ("mix", 0, 16)]:
            out = channels.decode(channels.encode(selected, method, bf, four, 2))
            k, v = out[0]
            assert (
                k.shape == v.shape == x.shape
                and torch.equal(k[:, :, -8:], x[:, :, -8:])
                and torch.equal(v[:, :, -8:], x[:, :, -8:])
            )
            assert torch.isfinite(k).all() and torch.isfinite(v).all()
            if length > 8:
                _lengths, _tail, page, qmean, valid, values = selected
                lo = values.amin(-1, keepdim=True).half().float()
                st = ((values.amax(-1, keepdim=True).float() - lo) / 3).half().float()
                refv = (
                    lo
                    + st
                    * ((values.float() - lo) / st.clamp_min(1e-10)).round().clamp(0, 3)
                ).bfloat16()
                assert torch.equal(
                    v[:, :, : length - 8], refv.reshape(36, 1, 8, length - 8, 128)[0]
                )
                order = channels.rank_pages(page, qmean, valid, method)
                if length == 73:
                    kc = x[0, :, :65].float()
                    page0 = kc[:, :64].transpose(1, 2)
                    qabs = q.float().reshape(8, 4, -1, 128).abs().mean((1, 2))
                    score = (
                        page0.abs().mean(-1)
                        if method == "kitty"
                        else qabs * ((page0.amax(-1) - page0.amin(-1)) / 3)
                    )
                    assert torch.equal(
                        order[:16:2], score.argsort(descending=True, stable=True)
                    )
                src = page.gather(1, order[:, :, None].expand(-1, -1, 64))
                pieces = []
                for bits, a, b in (
                    (16, 0, bf),
                    (4, bf, bf + four),
                    (2, bf + four, 128),
                ):
                    if a == b:
                        continue
                    part = src[:, a:b].float()
                    if bits != 16:
                        lo = part.amin(-1, keepdim=True).half().float()
                        step = (
                            ((part.amax(-1, keepdim=True) - lo) / (2**bits - 1))
                            .half()
                            .float()
                        )
                        part = lo + step * (
                            (part - lo) / step.clamp_min(1e-10)
                        ).round().clamp(0, 2**bits - 1)
                    pieces.append(part.bfloat16())
                ref = torch.empty_like(page).scatter_(
                    1, order[:, :, None].expand_as(page), torch.cat(pieces, 1)
                )
                ref = (
                    ref.reshape(36, 8, -1, 128, 64)[0]
                    .transpose(2, 3)
                    .reshape(1, 8, -1, 128)
                )
                assert torch.equal(k[:, :, : length - 8], ref[:, :, : length - 8])
    print(
        "Short-page, channel ranking, selector, packing and exact-tail checks passed",
        flush=True,
    )


@torch.inference_mode()
def calibrate():
    shard = int(os.environ["SLURM_ARRAY_TASK_ID"])
    OUT.mkdir(exist_ok=True)
    check()
    model, tok = load_model(), tokenizer()
    p50 = codec(ROOT / "calibration_variants/D_grouped/compress.py", 0.05, model, tok)
    c = channels.KVCompressor(model, tok)
    target = 0
    scores = {}
    overhead = [
        wire_size(torch.empty(8192 + i, dtype=torch.uint8)) - 8192 - i
        for i in range(64)
    ]
    rows = 0
    for lang, seed in (("en", 42), ("zh", 43)):
        rng = random.Random(seed)
        for i in range(96):
            text, _ = passage(rng, i, lang, 0)
            if i % 8 != shard:
                continue
            ids = torch.tensor([prompt_ids(tok, text)], device="cuda")
            _, kv, qs = prefill(model, ids, window=32)
            target += wire_size(p50.compress(kv, qs, {}))
            selected = c.selected(kv, qs)
            del kv, qs
            _lengths, tail, page, q, valid, v = selected
            tailbytes = len(channels.zipped(tail))
            vs = {
                bits: len(channels.zipped(channels.quant_rows(v, bits)))
                for bits in (2, 4)
            }
            for method in ("kitty", "mix"):
                order = channels.rank_pages(page, q, valid, method)
                fixed = 147 + 67 * 4 + tailbytes + len(channels.zipped(order.byte()))
                cs = {}
                for bits in (2, 4, 16):
                    chunks = channels.key_streams(page, order, bits, 0, 128)
                    cum = [0]
                    for chunk in chunks:
                        cum.append(cum[-1] + len(chunk))
                    cs[bits] = cum
                for bf, four, vb in options(method):
                    a, b = bf // 2, (bf + four) // 2
                    n = (
                        fixed
                        + vs[vb]
                        + cs[16][a]
                        + cs[4][b]
                        - cs[4][a]
                        + cs[2][-1]
                        - cs[2][b]
                    )
                    size = n + overhead[n % 64]
                    key = f"{method},{bf},{four},{vb}"
                    scores[key] = scores.get(key, 0) + size
                    if i == shard and bf == 0 and four == 16 and vb == 2:
                        assert size == wire_size(
                            channels.encode(selected, method, bf, four, vb)
                        )
            rows += 1
            print(lang, i, flush=True)
    (OUT / f"{shard}.json").write_text(
        json.dumps({"n": rows, "target": target, "sizes": scores})
    )


def freeze():
    rows = [json.loads((OUT / f"{i}.json").read_text()) for i in range(8)]
    assert sum(r["n"] for r in rows) == 192
    target = sum(r["target"] for r in rows)
    sizes = {k: sum(r["sizes"][k] for r in rows) for k in rows[0]["sizes"]}

    def size(method, params):
        return sizes[",".join(map(str, (method, *params)))]

    def joint(params):
        a, b = (size(m, params) for m in ("kitty", "mix"))
        return max(abs(a - target), abs(b - target)), a + b, params

    pair = min(options("kitty"), key=joint)
    mix = min(
        options("mix"), key=lambda p: (abs(size("mix", p) - target), size("mix", p), p)
    )
    recipes = {
        "KIT": ("kitty", 0, 16, 2),
        "MIX": ("mix", 6, 38, 2),
        "HYB": ("mix", 0, 16, 2),
        "KMT": ("kitty", *pair),
        "MMT": ("mix", *mix),
        "HMT": ("mix", *pair),
    }
    # Native MIX uses 38 INT4 channels, outside the calibration grid.
    report = {
        "n": 192,
        "target": target,
        "recipes": recipes,
        "matched_bytes": {
            k: size(v[0], v[1:]) for k, v in recipes.items() if k.endswith("MT")
        },
        "grid_bytes": sizes,
    }
    (OUT / "locked.json").write_text(json.dumps(report))
    print(recipes, report["matched_bytes"], target)


if __name__ == "__main__":
    {"check": check, "freeze": freeze, "calibrate": calibrate}[sys.argv[1]]()
