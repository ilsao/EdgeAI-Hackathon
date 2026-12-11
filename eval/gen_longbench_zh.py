"""LongBench Chinese tasks -> harness jsonl (4k-16k tokens). usage: gen_longbench_zh.py PER OUT_H1 OUT_H2"""
import json, os, random, sys
from transformers import AutoTokenizer
tok = AutoTokenizer.from_pretrained(os.environ.get("QWEN_PATH", "models/Qwen3-8B"))
D = os.environ.get("LONGBENCH_DIR", "ext/longbench/")
P = json.load(open(D + "dataset2prompt.json")); M = json.load(open(D + "dataset2maxlen.json"))
TASKS = {"multifieldqa_zh": "f1zh", "dureader": "f1zh", "passage_retrieval_zh": "part", "lsht": "part"}
per, o1, o2 = int(sys.argv[1]), sys.argv[2], sys.argv[3]
rng = random.Random(0)
f1, f2 = open(o1, "w"), open(o2, "w")
for t, met in TASKS.items():
    cand = []
    for r in map(json.loads, open(D + "data/" + t + ".jsonl")):
        prompt = P[t].format(**r)
        text = tok.apply_chat_template([{"role": "user", "content": prompt}], tokenize=False,
                                       add_generation_prompt=True, enable_thinking=False)
        n = len(tok(text).input_ids)
        if 4000 <= n <= 16000:
            cand.append((r, prompt, n))
    rng.shuffle(cand)
    for j, (r, prompt, n) in enumerate(cand[:per]):
        ex = {"id": f"zh_{t}_{j}", "task": t, "prompt": prompt, "answers": r["answers"],
              "metric": met, "max_new": M[t], "ntok": n}
        (f1 if j % 2 == 0 else f2).write(json.dumps(ex, ensure_ascii=False) + "\n")
    print(t, "candidates", len(cand), flush=True)
