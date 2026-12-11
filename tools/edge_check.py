"""Edge-case lengths for a submission file: for each S, build a context of exactly S
tokens (chat-template user header + document, no question), then
  prefill -> compress (time, peak memory, input KV untouched) -> torch.save ->
  fresh instance decompress under PoisonModel -> validate -> decode a short question.

  python tools/edge_check.py --compressor submissions/v2_kp30_qw/compress.py [--lens 5 50 ...]
"""
import argparse
import gc
import io
import os
import sys

import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "harness"))
import lib  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--compressor", required=True)
    ap.add_argument("--lens", type=int, nargs="+",
                    default=[1, 2, 3, 5, 9, 17, 50, 500, 1999, 2004, 2011, 4011, 24000, 32000])
    args = ap.parse_args()
    model, tok = lib.load_model()
    eos = lib.eos_token_ids(model, tok)
    mod = lib.load_compressor_module(args.compressor)
    comp = mod.KVCompressor(model, tok)
    qw = getattr(comp, "query_window", 64)
    rows = sorted(lib.load_jsonl(os.path.join(ROOT, "data", "lbfull.jsonl")), key=lambda e: -e["n_tokens"])
    text = "\n\n".join(r["prompt"] for r in rows[:4])                 # > 32k tokens of real text
    full = lib.build_prompt_ids(tok, text)[0]
    q_ids = tok.encode("\n\nQuestion: What is this document about?\nAnswer briefly.<|im_end|>\n"
                       "<|im_start|>assistant\n<think>\n\n</think>\n\n", add_special_tokens=False)
    fails = 0
    for S in args.lens:
        try:
            ids = full[:S][None].cuda()
            kv, q, _ = lib.prefill(model, ids, comp, qw)
            snap = [(k.clone(), v.clone()) for k, v in kv[:3]] + [(kv[-1][0].clone(), kv[-1][1].clone())]
            torch.cuda.synchronize(); torch.cuda.reset_peak_memory_stats()
            base = torch.cuda.memory_allocated()
            t0 = lib.sync()
            obj = comp.compress(kv, q, {"input_ids": ids, "context_length": S, "query_window": qw})
            t1 = lib.sync()
            extra = (torch.cuda.max_memory_allocated() - base) / 2**30
            untouched = all(torch.equal(a, kv[i][0]) and torch.equal(b, kv[i][1])
                            for i, (a, b) in zip([0, 1, 2, 35], snap))
            buf = io.BytesIO(); torch.save(obj, buf); size = buf.tell()
            del kv, q, snap, obj
            gc.collect(); torch.cuda.empty_cache()
            buf.seek(0)
            obj2 = torch.load(buf, weights_only=False)
            fresh = mod.KVCompressor(model, tok)
            t2 = lib.sync()
            with lib.PoisonModel(model):
                out = fresh.decompress(obj2)
            t3 = lib.sync()
            cache = lib.validate_decompressed(out, S)
            vis_min = min(int(m.sum(-1).min()) for _, _, m in cache)
            finite = all(bool(torch.isfinite(k[m[..., None].expand_as(k)].float()).all()
                              and torch.isfinite(v[m[..., None].expand_as(v)].float()).all())
                         for k, v, m in cache)
            toks = lib.greedy_decode(model, tok, cache, S, force_ids=q_ids, max_new_tokens=12, eos_ids=eos)
            ans = tok.decode(toks, skip_special_tokens=True)
            ok = untouched and finite and vis_min >= 1 and size < 2 * lib.original_kv_bytes(S) and extra < 12
            fails += not ok
            print(f"{'OK ' if ok else 'BAD'} S={S:6d} ratio={lib.original_kv_bytes(S) / size:7.2f}x "
                  f"comp={t1 - t0:5.2f}s dec={t3 - t2:5.2f}s peak+{extra:5.2f}GiB vis_min={vis_min:5d} "
                  f"kv_untouched={untouched} finite={finite} out={ans!r:.50}", flush=True)
            del out, cache, obj2
            gc.collect(); torch.cuda.empty_cache()
        except Exception as e:  # noqa: BLE001
            fails += 1
            import traceback
            traceback.print_exc()
            print(f"BAD S={S}: {type(e).__name__}: {e}", flush=True)
            gc.collect(); torch.cuda.empty_cache()
    print("ALL EDGE OK" if fails == 0 else f"{fails} EDGE FAILURES")


if __name__ == "__main__":
    main()
