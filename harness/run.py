"""Run a compressor on an eval set.

Default: two separate processes (compress, then decompress+decode), talking
only through files of torch.save bytes, exactly like the grader.
--single: one process (faster, for sweeps); still re-creates the compressor
and poisons the model during decompress.

  python harness/run.py --compressor compress.py --data data/dev.jsonl --name v1
  python harness/run.py ... --cfg '{"budget": 0.08}' --single
"""
import argparse
import gc
import io
import json
import os
import subprocess
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import lib  # noqa: E402
import torch  # noqa: E402


def make_compressor(args, model, tok):
    mod = lib.load_compressor_module(args.compressor)
    if args.cfg:
        mod.CONFIG.update(json.loads(args.cfg))
    return mod, mod.KVCompressor(model, tok)


def stage_compress(args, model, tok, examples, out_dir):
    mod, comp = make_compressor(args, model, tok)
    qw = getattr(comp, "query_window", 64)
    os.makedirs(os.path.join(out_dir, "obj"), exist_ok=True)
    recs = []
    for ex in examples:
        q_ids = None
        if args.defer_question:
            ids, split = lib.question_split(tok, ex)
            q_ids = ids[0, split:].tolist()
            ids = ids[:, :split].cuda()
        else:
            ids = lib.build_prompt_ids(tok, ex["prompt"]).cuda()
        S = ids.shape[1]
        t0 = lib.sync()
        kv, queries, logits = lib.prefill(model, ids, comp, qw)
        t1 = lib.sync()
        info = {"input_ids": ids, "context_length": S, "query_window": qw}
        obj = comp.compress(kv, queries, info)
        t2 = lib.sync()
        buf = io.BytesIO()
        torch.save(obj, buf)
        size = buf.tell()
        t3 = lib.sync()
        with open(os.path.join(out_dir, "obj", f"{ex['id']}.pt"), "wb") as f:
            f.write(buf.getvalue())
        rec = {"id": ex["id"], "S": S, "size": size, "orig": lib.original_kv_bytes(S),
               "first_token": int(logits.argmax()), "last_token": int(ids[0, -1]),
               "t_prefill": t1 - t0, "t_compress": t2 - t1, "t_save": t3 - t2,
               "peak_gb": torch.cuda.max_memory_allocated() / 2**30}
        if q_ids is not None:
            rec["q_ids"] = q_ids
        recs.append(rec)
        print(f"[C] {ex['id']:<28} S={S:6d} ratio={rec['orig']/size:8.2f} "
              f"prefill={rec['t_prefill']:.2f}s comp={rec['t_compress']:.2f}s", flush=True)
        del kv, queries, obj, buf
        gc.collect(); torch.cuda.empty_cache(); torch.cuda.reset_peak_memory_stats()
    with open(os.path.join(out_dir, "compress.jsonl"), "w") as f:
        for r in recs:
            f.write(json.dumps(r) + "\n")
    return recs


def stage_decompress(args, model, tok, examples, out_dir):
    mod, comp = make_compressor(args, model, tok)
    eos = lib.eos_token_ids(model, tok)
    crec = {r["id"]: r for r in lib.load_jsonl(os.path.join(out_dir, "compress.jsonl"))}
    modes = ["prefill", "recompute"] if args.mode == "both" else [args.mode]
    recs = []
    for ex in examples:
        c = crec[ex["id"]]
        t0 = lib.sync()
        obj = torch.load(os.path.join(out_dir, "obj", f"{ex['id']}.pt"), weights_only=False)
        with lib.PoisonModel(model):
            out = comp.decompress(obj)
            t1 = lib.sync()
        cache = lib.validate_decompressed(out, c["S"])
        del out, obj
        rec = {"id": ex["id"], "t_decompress": t1 - t0,
               "L": [int(k.shape[2]) for k, _, _ in cache],
               "visible_frac": sum(int(m.sum()) if m is not None else k.shape[1] * k.shape[2]
                                   for k, _, m in cache) / (36 * 8 * c["S"])}
        mnt = ex.get("max_new_tokens", args.max_new)
        for mode in modes:
            t2 = lib.sync()
            if "q_ids" in c:        # question arrives at decode time
                toks = lib.greedy_decode(model, tok, cache, c["S"], force_ids=c["q_ids"],
                                         max_new_tokens=mnt, eos_ids=eos)
            elif mode == "prefill":
                toks = lib.greedy_decode(model, tok, cache, c["S"], first_token=c["first_token"],
                                         max_new_tokens=mnt, eos_ids=eos)
            else:
                toks = lib.greedy_decode(model, tok, cache, c["S"], last_token_id=c["last_token"],
                                         max_new_tokens=mnt, eos_ids=eos)
            rec[f"out_{mode}"] = tok.decode(toks, skip_special_tokens=True)
            rec[f"t_decode_{mode}"] = lib.sync() - t2
        recs.append(rec)
        print(f"[D] {ex['id']:<28} vis={rec['visible_frac']:.3f} "
              + " | ".join(f"{m}: {rec['out_'+m]!r:.60}" for m in modes), flush=True)
        del cache
        gc.collect(); torch.cuda.empty_cache()
    with open(os.path.join(out_dir, "decompress.jsonl"), "w") as f:
        for r in recs:
            f.write(json.dumps(r) + "\n")
    return recs


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--compressor", default=os.path.join(lib.ROOT, "compress.py"))
    ap.add_argument("--data", default=os.path.join(lib.ROOT, "data", "dev.jsonl"))
    ap.add_argument("--name", required=True)
    ap.add_argument("--cfg", default="")
    ap.add_argument("--stage", choices=["all", "compress", "decompress"], default="all")
    ap.add_argument("--single", action="store_true")
    ap.add_argument("--mode", choices=["prefill", "recompute", "both"], default="both")
    ap.add_argument("--max-new", type=int, default=48)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--filter", default="", help="substring filter on example id")
    ap.add_argument("--keep-obj", action="store_true", help="keep results/<name>/obj after scoring")
    ap.add_argument("--shard", default="", help="k/n: run only examples[k::n] (see tools/prun.py)")
    ap.add_argument("--no-score", action="store_true")
    ap.add_argument("--defer-question", action="store_true",
                    help="compress only the context; feed the question at decode time")
    args = ap.parse_args()

    out_dir = os.path.join(lib.ROOT, "results", args.name)
    os.makedirs(out_dir, exist_ok=True)
    examples = lib.load_jsonl(args.data)
    if args.filter:
        examples = [e for e in examples if args.filter in e["id"]]
    if args.limit:
        examples = examples[: args.limit]
    if args.shard:
        k, n = (int(x) for x in args.shard.split("/"))
        examples = examples[k::n]

    if args.stage == "all" and not args.single:
        with open(os.path.join(out_dir, "config.json"), "w") as f:
            json.dump(vars(args), f, indent=1)
        base = [sys.executable, os.path.abspath(__file__)] + [a for a in sys.argv[1:]]
        for st in ("compress", "decompress"):
            r = subprocess.run(base + ["--stage", st])
            if r.returncode != 0:
                sys.exit(r.returncode)
        if not args.no_score:
            subprocess.run([sys.executable, os.path.join(lib.ROOT, "harness", "score.py"),
                            "--name", args.name, "--data", args.data])
        drop_obj(args, out_dir)
        return

    model, tok = lib.load_model()
    if args.stage in ("all", "compress"):
        stage_compress(args, model, tok, examples, out_dir)
    if args.stage == "all":
        # simulate the fresh process as far as possible inside one process
        gc.collect(); torch.cuda.empty_cache()
    if args.stage in ("all", "decompress"):
        stage_decompress(args, model, tok, examples, out_dir)
    if args.stage == "all":
        with open(os.path.join(out_dir, "config.json"), "w") as f:
            json.dump(vars(args), f, indent=1)
        if not args.no_score:
            subprocess.run([sys.executable, os.path.join(lib.ROOT, "harness", "score.py"),
                            "--name", args.name, "--data", args.data])
        drop_obj(args, out_dir)


def drop_obj(args, out_dir):
    """The serialized objects are only needed between the two stages; sizes are in
    compress.jsonl. Remove them after scoring unless --keep-obj (disk is shared)."""
    if not args.keep_obj:
        import shutil
        shutil.rmtree(os.path.join(out_dir, "obj"), ignore_errors=True)


if __name__ == "__main__":
    main()
