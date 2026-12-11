import os, sys, json
sys.path.insert(0, os.environ.get("LONGBENCH_EVAL_DIR", __file__.rsplit("/", 1)[0]))  # dir with LongBench metrics.py + eval.py (saved as eval_lb.py)
from eval_lb import dataset2metric
data = {json.loads(l)["id"]: json.loads(l) for l in open(sys.argv[1])}
def sc(row, text):
    if row["task"] in {"trec", "triviaqa", "samsum", "lsht"}: text = text.lstrip("\n").split("\n")[0]
    return max(dataset2metric[row["task"]](text, a, all_classes=row["classes"]) for a in row["answers"])
b = {r["id"]: r for r in json.load(open(sys.argv[2]))}; v = {r["id"]: r for r in json.load(open(sys.argv[3]))}
tot = [0, 0]
rows = []
for k in v:
    bs, vs = sc(data[k], b[k]["pred"]), sc(data[k], v[k]["pred"]); tot[0] += bs; tot[1] += vs
    if abs(bs - vs) > 0.05: rows.append((vs - bs, data[k]["task"], bs, vs, v[k]["pred"][:60].replace("\n", " ")))
print("base total %.2f  run total %.2f  diff %.2f" % (tot[0], tot[1], tot[1] - tot[0]))
for r in sorted(rows)[:int(sys.argv[4]) if len(sys.argv) > 4 else 8]: print("  %+.2f %-20s %.2f->%.2f %s" % r)
