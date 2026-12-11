"""Uncompressed reference: prefill + greedy decode on the full KV with the same
decode loop the compressed runs use.

  python harness/baseline.py --data data/dev.jsonl
writes results/baseline/<data stem>.jsonl
"""
import argparse
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import lib  # noqa: E402
import torch  # noqa: E402


class _NoObserve:
    pass


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default=os.path.join(lib.ROOT, "data", "dev.jsonl"))
    ap.add_argument("--max-new", type=int, default=48)
    ap.add_argument("--hf-check", action="store_true", help="also compare with HF generate")
    ap.add_argument("--shard", default="", help="k/n: only examples[k::n], written to <stem>__s<k>.jsonl")
    args = ap.parse_args()
    examples = lib.load_jsonl(args.data)
    suffix = ""
    if args.shard:
        k, n = (int(x) for x in args.shard.split("/"))
        examples = examples[k::n]
        suffix = f"__s{k}"
    model, tok = lib.load_model()
    eos = lib.eos_token_ids(model, tok)
    out_dir = os.path.join(lib.ROOT, "results", "baseline")
    os.makedirs(out_dir, exist_ok=True)
    stem = os.path.splitext(os.path.basename(args.data))[0]
    recs = []
    for ex in examples:
        ids = lib.build_prompt_ids(tok, ex["prompt"]).cuda()
        S = ids.shape[1]
        t0 = lib.sync()
        kv, _, logits = lib.prefill(model, ids, _NoObserve(), 1)
        t1 = lib.sync()
        cache = [(k, v, None) for k, v in kv]
        mnt = ex.get("max_new_tokens", args.max_new)
        toks = lib.greedy_decode(model, tok, cache, S, first_token=int(logits.argmax()),
                                 max_new_tokens=mnt, eos_ids=eos)
        t2 = lib.sync()
        rec = {"id": ex["id"], "S": S, "out": tok.decode(toks, skip_special_tokens=True),
               "t_prefill": t1 - t0, "t_decode": t2 - t1}
        if args.hf_check:
            g = model.generate(ids, max_new_tokens=mnt, do_sample=False, temperature=None,
                               top_p=None, top_k=None)
            rec["out_hf"] = tok.decode(g[0, S:], skip_special_tokens=True)
        recs.append(rec)
        ok = any(a.lower() in rec["out"].lower() for a in ex["answers"])
        print(f"{ex['id']:<28} S={S:6d} ok={int(ok)} out={rec['out']!r:.70}"
              + (f" hf_same={rec['out_hf'] == rec['out']}" if args.hf_check else ""), flush=True)
        del kv, cache
        torch.cuda.empty_cache()
    with open(os.path.join(out_dir, stem + suffix + ".jsonl"), "w") as f:
        for r in recs:
            f.write(json.dumps(r) + "\n")


if __name__ == "__main__":
    main()
