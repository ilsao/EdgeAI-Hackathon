import json, sys, ast, re, string
from collections import Counter
data = {json.loads(l)["id"]: json.loads(l) for l in open("data/mix.jsonl")}
base = {json.loads(l)["id"]: json.loads(l)["out"] for l in open("results/baseline/mix.jsonl")}
def A(d): a = d["answers"]; a = ast.literal_eval(a) if isinstance(a, str) else a; return a if isinstance(a, list) else [a]
def contains(p, d): return float(any(str(g).lower() in p.lower() for g in A(d)))
def zn(s): return re.sub(r"[\s" + re.escape(string.punctuation) + "，。！？；：、“”‘’（）《》【】…—·「」]", "", s.lower())
def cf1(p, d):
    b = 0.0
    for g in A(d):
        x, y = list(zn(p)), list(zn(str(g))); c = sum((Counter(x) & Counter(y)).values())
        if c: b = max(b, 2 * c / (len(x) + len(y)))
    return b
zh = lambda i: i.startswith("lbz_")
metric = lambda i: cf1 if zh(i) else contains
tasks = sorted({d["task"] for d in data.values()})
# tasks whose uncompressed score is too small to be meaningful are reported but excluded from min/mean
runs = sys.argv[1:]
rows = []
for r in runs:
    o = {json.loads(l)["id"]: json.loads(l)["out_recompute"] for l in open(f"results/{r}/decompress.jsonl")}
    c = [json.loads(l) for l in open(f"results/{r}/compress.jsonl")]
    sz = {x["id"]: (x["orig"], x["size"]) for x in c}
    rat = lambda f: sum(sz[i][0] for i in sz if f(i)) / sum(sz[i][1] for i in sz if f(i))
    per = {}
    for t in tasks:
        ids = [i for i in data if data[i]["task"] == t]
        b = sum(metric(i)(base[i], data[i]) for i in ids)
        per[t] = (100 * sum(metric(i)(o[i], data[i]) for i in ids) / b if b > 0 else None, b)
    ok = {t: v for t, (v, b) in per.items() if v is not None and b >= 5}
    en = [v for t, v in ok.items() if not t.endswith("_zh") and t not in ("dureader", "vcsum", "lsht")]
    zz = [v for t, v in ok.items() if t.endswith("_zh") or t in ("dureader", "vcsum", "lsht")]
    worst = sorted(ok.items(), key=lambda x: x[1])[:3]
    same = 100 * sum(o[i].strip() == base[i].strip() for i in data) / len(data)
    print(f"{r:14} ratio en {rat(lambda i: not zh(i)):5.1f}x zh {rat(zh):5.1f}x | task-avg en {sum(en)/len(en):6.1f} zh {sum(zz)/len(zz):6.1f} | same {same:4.1f}% | worst: " + ", ".join(f"{t} {v:.0f}" for t, v in worst))
    rows.append((r, per))
print("\nper task (relative; base sum in parens)")
print(f"{'task':22}" + "".join(f"{r[3:]:>12}" for r in runs))
for t in tasks:
    b = rows[0][1][t][1]
    print(f"{t:16}({b:4.0f})" + "".join(f"{(p[t][0] if p[t][0] is not None else float('nan')):12.1f}" for _, p in rows))
