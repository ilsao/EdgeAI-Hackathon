"""Port check + rate/distortion match against the teammate's plus3 submission.

For a few prompts (question deferred): (1) our _tm_scores / _tm_choose vs the teammate's
importance() / choose() (score diff, mask agreement); (2) the teammate's compress/decompress
size and K / V error on the kept non-edge positions; (3) ours (scorer tm, same budget, edge_raw)
over a grid of quantizer steps.  K error is query-energy weighted (last prompt queries).

  python tools/tm_match.py --ours exp_tm/compress.py --theirs <dir>/compress.py --cfg '{...}'
"""
import argparse
import io
import json
import os
import sys

import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "harness"))
import lib  # noqa: E402


def errors(kv, W, get_rows, n):
    """get_rows(li, h) -> (pos LongTensor, K rows, V rows) reconstructed (post-RoPE) for kept,
    non-edge positions.  Returns (relK weighted, relV)."""
    ek = nk = ev = nv = 0.0
    for li in range(36):
        k0, v0 = kv[li][0][0].float(), kv[li][1][0].float()
        for h in range(8):
            pos, K, V = get_rows(li, h)
            keep = (pos >= 4) & (pos < n - 8)
            pos, K, V = pos[keep], K[keep].float(), V[keep].float()
            if pos.numel() == 0:
                continue
            w = W[li][h]
            kt, vt = k0[h, pos], v0[h, pos]
            ek += float(((K - kt).pow(2) * w).sum()); nk += float(((kt - kt.mean(0)).pow(2) * w).sum())
            ev += float((V - vt).pow(2).sum()); nv += float(vt.pow(2).sum())
    return ek / nk, ev / nv


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ours", required=True)
    ap.add_argument("--theirs", required=True)
    ap.add_argument("--cfg", default="{}")
    ap.add_argument("--data", default=os.path.join(ROOT, "data", "mix.jsonl"))
    ap.add_argument("--tasks", default="qasper,hotpotqa,gov_report,lcc,triviaqa,musique")
    args = ap.parse_args()
    model, tok = lib.load_model()
    mo = lib.load_compressor_module(args.ours)
    mo.CONFIG.update(json.loads(args.cfg))
    ours = mo.KVCompressor(model, tok)
    base_cfg = dict(ours.cfg)
    mt = lib.load_compressor_module(args.theirs)
    theirs = mt.KVCompressor(model, tok)
    budget = base_cfg["budget"]
    assert abs(theirs.cfg["keep"] - budget) < 1e-9, (theirs.cfg, budget)
    rows = lib.load_jsonl(args.data)
    exs = [[r for r in rows if r["task"] == t][5] for t in args.tasks.split(",")]
    grid = [(0.5, 0.7, False), (0.5, 0.8, False), (0.5, 0.6, False)]
    if base_cfg.get("pca_ok"):
        grid += [(0.55, 0.6, True), (0.55, 0.7, True), (0.55, 0.8, True), (0.6, 0.9, True), (0.5, 0.7, True)]
    agg = {}
    for ex in exs:
        ids, split = lib.question_split(tok, ex)
        ids = ids[:, :split].cuda()
        S = ids.shape[1]
        info = {"input_ids": ids, "context_length": S, "query_window": 64}
        kv, q, _ = lib.prefill(model, ids, ours, 64)
        q32 = [x[:, :, -32:] for x in q]
        W = [q[li][0].float().pow(2).mean(1).view(8, 4, 128).mean(1) for li in range(36)]
        # (1) port check
        sc_o = ours._tm_scores(kv, info)
        ours._qw = None
        sc_t = theirs.importance(kv, q32, info)
        rel = float((sc_o - sc_t).abs().max() / sc_t[torch.isfinite(sc_t)].abs().max())
        m_o, m_t = ours._tm_choose(sc_o, budget), theirs.choose(sc_t)
        agree = float((m_o == m_t).float().mean())
        print(f"{ex['id']:28} S={S} score maxreldiff={rel:.2e} mask agree={agree:.6f} "
              f"kept={float(m_o.float().mean()):.4f}/{float(m_t.float().mean()):.4f}", flush=True)
        # (2) theirs
        obj = theirs.compress(kv, q32, info)
        buf = io.BytesIO(); torch.save(obj, buf); size_t = buf.tell()
        out = theirs.decompress(obj)

        def rows_t(li, h):
            pos = m_t[li, h].nonzero().flatten()
            return pos, out[li][0][0, h, :pos.numel()], out[li][1][0, h, :pos.numel()]
        rk, rv = errors(kv, W, rows_t, S)
        a = agg.setdefault("theirs", [0, 0, 0.0, 0.0]); a[0] += size_t; a[1] += lib.original_kv_bytes(S)
        a[2] += rk / len(exs); a[3] += rv / len(exs)
        print(f"   theirs ratio={lib.original_kv_bytes(S) / size_t:6.2f}x relK={rk:.4f} relV={rv:.4f}", flush=True)
        # (3) ours over the grid
        for ks, vs, pca in grid:
            ours.cfg = dict(base_cfg)
            ours.cfg.update({"k_step": ks, "v_step": vs, "pca": pca, "pca_k_step": ks, "pca_v_step": vs})
            obj = ours.compress(kv, q, info)
            buf = io.BytesIO(); torch.save(obj, buf); size = buf.tell()
            out_o = ours.decompress(obj)

            def rows_o(li, h):
                m = out_o[li][2][0, h]
                pos = m.nonzero().flatten()
                return pos, out_o[li][0][0, h, pos], out_o[li][1][0, h, pos]
            mm = torch.stack([out_o[li][2][0] for li in range(36)])
            rk, rv = errors(kv, W, rows_o, S)
            key = f"ours k={ks} v={vs} pca={pca}"
            a = agg.setdefault(key, [0, 0, 0.0, 0.0]); a[0] += size; a[1] += lib.original_kv_bytes(S)
            a[2] += rk / len(exs); a[3] += rv / len(exs)
            print(f"   {key:28} ratio={lib.original_kv_bytes(S) / size:6.2f}x relK={rk:.4f} relV={rv:.4f} "
                  f"mask==theirs {float((mm == m_t).float().mean()):.6f}", flush=True)
        ours.cfg = dict(base_cfg)
        del kv, q
        torch.cuda.empty_cache()
    print("\n=== aggregate")
    for key, a in agg.items():
        print(f"{key:30} ratio={a[1] / a[0]:6.2f}x  relK={a[2]:.4f}  relV={a[3]:.4f}")


if __name__ == "__main__":
    main()
