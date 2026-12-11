"""rescore.py DATA.jsonl BASE.json RUN.json [RUN2.json ...] -> LongBench-metric performance (ilsao style)"""
import os, sys, json, collections
sys.path.insert(0, os.environ.get("LONGBENCH_EVAL_DIR", __file__.rsplit("/", 1)[0]))  # dir with LongBench metrics.py + eval.py (saved as eval_lb.py)
from metrics import *
from eval_lb import dataset2metric
data = {json.loads(l)["id"]: json.loads(l) for l in open(sys.argv[1])}
def sc(row, text):
    if row["task"] in {"trec", "triviaqa", "samsum", "lsht"}:
        text = text.lstrip("\n").split("\n")[0]
    return max(dataset2metric[row["task"]](text, a, all_classes=row["classes"]) for a in row["answers"])
def load(f):
    return {r["id"]: r for r in json.load(open(f))}
base = load(sys.argv[2])
bs = {k: sc(data[k], r["pred"]) for k, r in base.items()}
for f in sys.argv[3:]:
    run = load(f); keys = [k for k in run if k in bs]
    rs = {k: sc(data[k], run[k]["pred"]) for k in keys}
    ob = {k: 36 * 2 * 8 * 128 * 2 * run[k]["n"] for k in keys}
    cb = sum(ob[k] / run[k]["ratio"] for k in keys)
    per = collections.defaultdict(lambda: [0.0, 0.0])
    for k in keys: per[data[k]["task"]][0] += bs[k]; per[data[k]["task"]][1] += rs[k]
    B, R = sum(bs[k] for k in keys), sum(rs.values())
    print(f"{f.split('/')[-1]:28s} n={len(keys):3d} perf={100*R/B:6.1f}  ratio={sum(ob.values())/cb:6.2f}  maxt={max(run[k]['time'] for k in keys):5.1f}s")
    print("   " + "  ".join(f"{t}:{100*v[1]/v[0]:.0f}" if v[0] else f"{t}:-" for t, v in sorted(per.items())))
