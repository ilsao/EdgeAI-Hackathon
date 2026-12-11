"""Shard one harness/run.py evaluation over several GPUs of this node, then merge
and score: results/<name>/ gets the merged compress.jsonl / decompress.jsonl.
Every shard keeps run.py's own mode (two processes by default).

  python tools/prun.py --gpus 8 -- --name X --data data/holdout3.jsonl --cfg '{...}' [run.py args]
"""
import argparse
import os
import shutil
import subprocess
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--gpus", type=int, default=int(os.environ.get("SLURM_GPUS_ON_NODE", 1)))
    ap.add_argument("--total", type=int, default=0, help="global shard count (multi-node); default = --gpus")
    ap.add_argument("--offset", type=int, default=0, help="first global shard index run on this node")
    ap.add_argument("--no-merge", action="store_true", help="only run this node's shards")
    ap.add_argument("--merge-only", action="store_true", help="only merge all --total shards and score")
    ap.add_argument("rest", nargs=argparse.REMAINDER)
    args = ap.parse_args()
    rest = [a for a in args.rest if a != "--"]
    name = rest[rest.index("--name") + 1]
    data = rest[rest.index("--data") + 1]
    n = args.total or args.gpus
    if not args.merge_only:
        run_shards(rest, name, n, args.offset, args.gpus)
    if not args.no_merge:
        merge_and_score(name, data, n)


def run_shards(rest, name, n, offset, gpus):
    procs = []
    for g in range(gpus):
        k = offset + g
        if k >= n:
            break
        sub = rest.copy()
        sub[sub.index("--name") + 1] = f"{name}__s{k}"
        env = dict(os.environ, CUDA_VISIBLE_DEVICES=str(g))
        log = open(os.path.join(ROOT, "results", "_sweeplogs", f"{name}__s{k}.log"), "w")
        cmd = [sys.executable, os.path.join(ROOT, "harness", "run.py"), *sub, "--shard", f"{k}/{n}", "--no-score"]
        procs.append(subprocess.Popen(cmd, env=env, stdout=log, stderr=subprocess.STDOUT))
    codes = [p.wait() for p in procs]
    if any(codes):
        print("shard exit codes:", codes)
        sys.exit(1)


def merge_and_score(name, data, n):
    out = os.path.join(ROOT, "results", name)
    os.makedirs(out, exist_ok=True)
    for fn in ("compress.jsonl", "decompress.jsonl"):
        with open(os.path.join(out, fn), "w") as f:
            for k in range(n):
                f.write(open(os.path.join(ROOT, "results", f"{name}__s{k}", fn)).read())
    shutil.copy(os.path.join(ROOT, "results", f"{name}__s0", "config.json"), os.path.join(out, "config.json"))
    for k in range(n):
        shutil.rmtree(os.path.join(ROOT, "results", f"{name}__s{k}"), ignore_errors=True)
    sys.exit(subprocess.call([sys.executable, os.path.join(ROOT, "harness", "score.py"),
                              "--name", name, "--data", data, "-v"]))


if __name__ == "__main__":
    main()
