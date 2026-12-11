"""Score a run against gold answers and against the uncompressed baseline.

  python harness/score.py --name v1 --data data/dev.jsonl
"""
import argparse
import json
import os
import re
import string
import sys
from collections import Counter, defaultdict

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import lib  # noqa: E402
import lbmetrics  # noqa: E402


def norm(s):
    return " ".join(s.strip().lower().split())


def exact(out, answers):
    return float(any(norm(out) == norm(a) for a in answers))


def contains(out, answers):
    return float(any(norm(a) in norm(out) for a in answers))


def _lbnorm(s):
    s = "".join(ch for ch in s.lower() if ch not in set(string.punctuation))
    return " ".join(re.sub(r"\b(a|an|the)\b", " ", s).split())


def f1(out, answers):
    """LongBench qa_f1 (token F1 after lower/punct/article normalization), max over answers."""
    best = 0.0
    p = _lbnorm(out).split()
    for a in answers:
        g = _lbnorm(a).split()
        c = sum((Counter(p) & Counter(g)).values())
        if c:
            best = max(best, 2 * c / (len(p) + len(g)))
    return best


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", required=True)
    ap.add_argument("--data", default=os.path.join(lib.ROOT, "data", "dev.jsonl"))
    ap.add_argument("--verbose", "-v", action="store_true")
    args = ap.parse_args()
    run_dir = os.path.join(lib.ROOT, "results", args.name)
    stem = os.path.splitext(os.path.basename(args.data))[0]
    exs = {e["id"]: e for e in lib.load_jsonl(args.data)}
    base = {r["id"]: r for r in lib.load_jsonl(os.path.join(lib.ROOT, "results", "baseline", stem + ".jsonl"))}
    comp = {r["id"]: r for r in lib.load_jsonl(os.path.join(run_dir, "compress.jsonl"))}
    dec = {r["id"]: r for r in lib.load_jsonl(os.path.join(run_dir, "decompress.jsonl"))}
    ids = [i for i in exs if i in comp and i in dec]
    modes = [m for m in ("prefill", "recompute") if f"out_{m}" in dec[ids[0]]]

    tot_orig = sum(comp[i]["orig"] for i in ids)
    tot_size = sum(comp[i]["size"] for i in ids)
    summary = {"name": args.name, "n": len(ids), "ratio": tot_orig / tot_size}
    print(f"== {args.name}: n={len(ids)}  compression ratio = {tot_orig / tot_size:.2f}x "
          f"({tot_size / 2**20:.1f} MiB / {tot_orig / 2**30:.2f} GiB)")
    for metric_name, fn in (("contains", contains), ("exact", exact), ("f1", f1)):
        b = sum(fn(base[i]["out"], exs[i]["answers"]) for i in ids)
        for m in modes:
            c = sum(fn(dec[i][f"out_{m}"], exs[i]["answers"]) for i in ids)
            perf = 100 * c / b if b else float("nan")
            summary[f"perf_{metric_name}_{m}"] = perf
            print(f"  [{metric_name:8s}] mode={m:9s} base={b:.0f}/{len(ids)} comp={c:.0f}/{len(ids)} "
                  f"performance={perf:.1f}")
    lb_ok = all(exs[i].get("task") in lbmetrics.METRIC for i in ids)

    def lbs(i, out):
        e = exs[i]
        return lbmetrics.score(e["task"], out, e["answers"], e.get("all_classes"))

    if lb_ok:
        # official LongBench per-task metric; perf = sum(comp) / sum(base) as on the OJ
        b = sum(lbs(i, base[i]["out"]) for i in ids)
        for m in modes:
            c = sum(lbs(i, dec[i][f"out_{m}"]) for i in ids)
            summary[f"perf_lb_{m}"] = 100 * c / b if b else float("nan")
            print(f"  [lb-official] mode={m:9s} base={b:.1f} comp={c:.1f} performance={100 * c / b:.1f}")
    for m in modes:
        same = sum(norm(dec[i][f"out_{m}"]) == norm(base[i]["out"]) for i in ids)
        summary[f"same_as_base_{m}"] = same / len(ids)
        print(f"  [same-as-uncompressed] mode={m:9s} {same}/{len(ids)} = {100 * same / len(ids):.1f}%")

    # per task breakdown
    by_task = defaultdict(list)
    for i in ids:
        by_task[exs[i].get("task", "?")].append(i)
    print(f"  {'task':<22}{'n':>3}{'ratio':>8}{'base':>6}{'comp':>6}{'same':>6}"
          + (f"{'lb_base':>9}{'lb_comp':>9}" if lb_ok else ""))
    m0 = modes[0]
    for t, tids in sorted(by_task.items()):
        r = sum(comp[i]["orig"] for i in tids) / sum(comp[i]["size"] for i in tids)
        b = sum(contains(base[i]["out"], exs[i]["answers"]) for i in tids)
        c = sum(contains(dec[i][f"out_{m0}"], exs[i]["answers"]) for i in tids)
        s = sum(norm(dec[i][f"out_{m0}"]) == norm(base[i]["out"]) for i in tids)
        extra = ""
        if lb_ok:
            lb_b = sum(lbs(i, base[i]["out"]) for i in tids)
            lb_c = sum(lbs(i, dec[i][f"out_{m0}"]) for i in tids)
            extra = f"{lb_b:>9.2f}{lb_c:>9.2f}"
        print(f"  {t:<22}{len(tids):>3}{r:>8.1f}{b:>6.0f}{c:>6.0f}{s:>6d}{extra}")

    worst = max(comp[i]["t_prefill"] + comp[i]["t_compress"] + comp[i]["t_save"]
                + dec[i]["t_decompress"] + dec[i].get(f"t_decode_{m0}", 0) for i in ids)
    summary["max_time"] = worst
    summary["max_t_compress"] = max(comp[i]["t_compress"] for i in ids)
    summary["max_t_decompress"] = max(dec[i]["t_decompress"] for i in ids)
    print(f"  max per-item time = {worst:.1f}s (compress max {summary['max_t_compress']:.2f}s, "
          f"decompress max {summary['max_t_decompress']:.2f}s)")

    diffs = [i for i in ids if norm(dec[i][f"out_{m0}"]) != norm(base[i]["out"])]
    if diffs:
        print("  -- differs from uncompressed (mode=%s):" % m0)
        for i in diffs[: (len(diffs) if args.verbose else 8)]:
            print(f"   {i:<28} gold={exs[i]['answers'][0]!r:.30} base={base[i]['out']!r:.50} comp={dec[i]['out_' + m0]!r:.50}")
    with open(os.path.join(run_dir, "summary.json"), "w") as f:
        json.dump(summary, f, indent=1)


if __name__ == "__main__":
    main()
