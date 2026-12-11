"""Rebuild ilsao/EdgeAI-Hackathon eval sets (dev / holdout A / confirmation B / audit C) from local LongBench by ID.
Split = 'original_delayed': prefill ends at the end of source['context'] inside the original prompt."""
import json, glob, os
D = os.environ.get("LONGBENCH_DIR", "ext/longbench/"); R = os.path.join(os.path.dirname(os.path.abspath(__file__)), "../data/ids/")
P = json.load(open(D + "dataset2prompt.json")); M = json.load(open(D + "dataset2maxlen.json"))
src = {}
for f in glob.glob(D + "data/*.jsonl"):
    t = os.path.basename(f)[:-6]
    if t.endswith("_e"): continue
    for l in open(f):
        r = json.loads(l); src[r["_id"]] = (t, r)
sets = {k: R + f"{k}-ids.json" for k in ("dev", "A", "B", "C")}
for k, f in sets.items():
    with open(f"data/il_{k}.jsonl", "w") as out:
        for it in json.load(open(f)):
            t, r = src[it["id"]]; assert t == it["task"]
            prompt = P[t].format(**r)
            ctx_end = prompt.index(r["context"]) + len(r["context"])
            out.write(json.dumps({"id": r["_id"], "task": t, "prompt": prompt, "answers": r["answers"],
                                  "classes": r.get("all_classes"), "max_new": M[t], "ctx_end": ctx_end,
                                  "metric": "lb"}, ensure_ascii=False) + "\n")
    print(k, "written")
