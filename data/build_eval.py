"""Build local eval sets (dev / holdout) of 4k-16k token prompts.

Synthetic RULER-like tasks use a wikitext haystack; real tasks come from
LongBench (data/raw/longbench/data/*.jsonl). Output jsonl rows:
  {"id", "task", "prompt", "answers": [...], "n_tokens", "max_new_tokens"}

  python data/build_eval.py
"""
import json
import os
import random
import string
import uuid

from transformers import AutoTokenizer

HERE = os.path.dirname(os.path.abspath(__file__))
LB = os.path.join(HERE, "raw", "longbench", "data")
WIKI = os.path.join(os.environ.get("HF_HOME", os.path.expanduser("~/.cache/huggingface")), "datasets",
                    "Salesforce___wikitext/wikitext-2-raw-v1/0.0.0",
                    "b08601e04326c79dfdd32d625aee71d232d685c3/wikitext-train.arrow")
MIN_TOK, MAX_TOK = 4000, 16000
LENGTHS = [4500, 7000, 10000, 13000, 15500]
LEN_W = [1, 1, 1.5, 2, 2]

tok = AutoTokenizer.from_pretrained("Qwen/Qwen3-8B")


def n_tokens(prompt):
    text = tok.apply_chat_template([{"role": "user", "content": prompt}], tokenize=False,
                                   add_generation_prompt=True, enable_thinking=False)
    return len(tok(text, add_special_tokens=False).input_ids)


# ------------------------------------------------------------------ haystack
def load_sentences():
    from datasets import Dataset
    ds = Dataset.from_file(WIKI)
    text = " ".join(t.strip() for t in ds["text"] if t.strip() and not t.strip().startswith("="))
    for a, b in ((" @-@ ", "-"), (" @,@ ", ","), (" @.@ ", "."), (" ,", ","), (" .", "."),
                 (" '", "'"), ("( ", "("), (" )", ")"), (" ;", ";"), (" :", ":")):
        text = text.replace(a, b)
    sents = [s.strip() + "." for s in text.split(". ") if len(s.split()) > 4]
    lens = [len(x) for x in tok(sents, add_special_tokens=False).input_ids]
    return sents, lens


SENTS, SLENS = None, None


def haystack(rng, n_tok):
    i = rng.randrange(len(SENTS) - 20000)
    out, tot = [], 0
    while tot < n_tok:
        out.append(SENTS[i]); tot += SLENS[i] + 1; i += 1
    return out


def insert(sents, needles, rng, depths=None):
    sents = list(sents)
    if depths is None:
        depths = [rng.random() for _ in needles]
    for nd, d in sorted(zip(needles, depths), key=lambda x: -x[1]):
        sents.insert(int(d * len(sents)), nd)
    return " ".join(sents)


def rand_key(rng):
    words = ["apple", "river", "falcon", "marble", "orchid", "copper", "lantern", "glacier",
             "meadow", "harbor", "violet", "thunder", "saffron", "willow", "cobalt", "ember",
             "quartz", "maple", "nebula", "pepper", "summit", "velvet", "canyon", "breeze"]
    return f"{rng.choice(words)}-{rng.choice(words)}"


def rand_num(rng):
    return str(rng.randrange(1000000, 9999999))


def rand_uuid(rng):
    return str(uuid.UUID(int=rng.getrandbits(128)))


NAMES = ["Margaret Okafor", "Tobias Lindqvist", "Priya Raghunathan", "Esteban Villalobos",
         "Hannah Kowalczyk", "Kenji Matsuda", "Amara Nwosu", "Dmitri Volkov", "Isla McAllister",
         "Rafael Domingues", "Signe Halvorsen", "Yusuf Demir", "Camille Fontaine", "Ngozi Eze"]

Q_NUM = "Answer with only the number, nothing else."


def syn_example(task, rng, target):
    body = target - 150
    hs = haystack(rng, body)
    if task == "niah_single":
        k, v = rand_key(rng), rand_num(rng)
        ctx = insert(hs, [f"One of the special magic numbers for {k} is: {v}."], rng)
        q = f"What is the special magic number for {k} mentioned in the provided text? {Q_NUM}"
        ans = [v]
    elif task == "niah_multikey":
        keys = []
        while len(keys) < 4:
            k = rand_key(rng)
            if k not in keys:
                keys.append(k)
        vals = [rand_num(rng) for _ in keys]
        ctx = insert(hs, [f"One of the special magic numbers for {k} is: {v}." for k, v in zip(keys, vals)], rng)
        j = rng.randrange(4)
        q = f"What is the special magic number for {keys[j]} mentioned in the provided text? {Q_NUM}"
        ans = [vals[j]]
    elif task == "niah_uuid":
        k, v = rand_key(rng), rand_uuid(rng)
        ctx = insert(hs, [f"The special magic UUID for {k} is: {v}."], rng)
        q = f"What is the special magic UUID for {k} mentioned in the provided text? Answer with only the UUID."
        ans = [v]
    elif task == "niah_name":
        op = rng.choice(["Bluebird", "Nightjar", "Ironwood", "Starfall", "Driftwood", "Silverline"])
        names = rng.sample(NAMES, 3)
        ops = [op] + rng.sample([o for o in ["Granite", "Halcyon", "Tempest", "Mosaic"]], 2)
        nds = [f"The field agent secretly assigned to Operation {o} is {n}." for o, n in zip(ops, names)]
        ctx = insert(hs, nds, rng)
        q = f"Who is the field agent assigned to Operation {op}? Answer with only the full name."
        ans = [names[0]]
    elif task == "niah_multiquery":
        keys = rng.sample(["apple-river", "falcon-ember", "glacier-pepper", "violet-summit", "cobalt-maple"], 2)
        vals = [rand_num(rng) for _ in keys]
        ctx = insert(hs, [f"One of the special magic numbers for {k} is: {v}." for k, v in zip(keys, vals)], rng)
        q = (f"What are the special magic numbers for {keys[0]} and {keys[1]}? "
             f"Answer in the format '<number for {keys[0]}>, <number for {keys[1]}>' and nothing else.")
        ans = [f"{vals[0]}, {vals[1]}"]
    elif task == "vt":
        def var():
            return "".join(rng.choice(string.ascii_uppercase) for _ in range(5))
        chains = []
        for _ in range(3):
            v0 = rand_num(rng)[:5]
            names = [var() for _ in range(4)]
            stm = [f"VAR {names[0]} = {v0}."] + [f"VAR {names[i]} = VAR {names[i-1]}." for i in range(1, 4)]
            chains.append((v0, names, stm))
        nds, dps = [], []
        for _, _, stm in chains:
            d = sorted(rng.random() for _ in stm)
            nds += stm; dps += d
        ctx = insert(hs, nds, rng, dps)
        v0, names, _ = chains[0]
        q = (f"Variable assignments are hidden in the text above. Follow the chain of assignments: "
             f"what numeric value does VAR {names[-1]} ultimately hold? {Q_NUM}")
        ans = [v0]
    elif task == "kv_uuid":
        n = max(20, (body // 60))
        pairs = [(rand_uuid(rng), rand_uuid(rng)) for _ in range(n)]
        j = rng.randrange(n)
        ctx = "JSON data:\n{" + ", ".join(f'"{a}": "{b}"' for a, b in pairs) + "}"
        q = (f'Extract the value corresponding to the specified key in the JSON object above.\n'
             f'Key: "{pairs[j][0]}"\nAnswer with only the value.')
        ans = [pairs[j][1]]
    else:
        raise ValueError(task)
    if task == "kv_uuid":
        prompt = ctx + "\n\n" + q
    else:
        prompt = ("Some special pieces of information are hidden inside the following text. "
                  "Read it carefully and remember them.\n\n" + ctx + "\n\n" + q)
    return prompt, ans


LB_PROMPTS = {
    "passage_retrieval_en": ("Here are 30 paragraphs from Wikipedia, along with an abstract. Please determine which paragraph the abstract is from.\n\n{context}\n\nThe following is an abstract.\n\n{input}\n\nPlease enter the number of the paragraph that the abstract is from. The answer format must be like \"Paragraph 1\", \"Paragraph 2\", etc.\n\nThe answer is: ", 16),
    "trec": ("Please determine the type of the question below. Here are some examples of questions.\n\n{context}\n{input}", 16),
    "triviaqa": ("Answer the question based on the given passage. Only give me the answer and do not output any other words. The following are some examples.\n\n{context}\n\n{input}", 32),
    "hotpotqa": ("Answer the question based on the given passages. Only give me the answer and do not output any other words.\n\nThe following are given passages.\n{context}\n\nAnswer the question based on the given passages. Only give me the answer and do not output any other words.\n\nQuestion: {input}\nAnswer:", 32),
    "2wikimqa": ("Answer the question based on the given passages. Only give me the answer and do not output any other words.\n\nThe following are given passages.\n{context}\n\nAnswer the question based on the given passages. Only give me the answer and do not output any other words.\n\nQuestion: {input}\nAnswer:", 32),
    "musique": ("Answer the question based on the given passages. Only give me the answer and do not output any other words.\n\nThe following are given passages.\n{context}\n\nAnswer the question based on the given passages. Only give me the answer and do not output any other words.\n\nQuestion: {input}\nAnswer:", 32),
    "multifieldqa_en": ("Read the following text and answer briefly.\n\n{context}\n\nNow, answer the following question based on the above text, only give me the answer and do not output any other words.\n\nQuestion: {input}\nAnswer:", 48),
    "passage_count": ("There are some paragraphs below sourced from Wikipedia. Some of them may be duplicates. Please carefully read these paragraphs and determine how many unique paragraphs there are after removing duplicates. In other words, how many non-repeating paragraphs are there in total?\n\n{context}\n\nPlease enter the final count of unique paragraphs after removing duplicates. The output format should only contain the number, such as 1, 2, 3, and so on.\n\nThe final answer is: ", 8),
    "repobench-p": ("Please complete the code given below. \n{context}{input}Next line of code:\n", 48),
    "samsum": ("Summarize the dialogue into a few short sentences. The following are some examples.\n\n{context}\n\n{input}", 48),
}

SYN_TASKS = ["niah_single", "niah_multikey", "niah_uuid", "niah_name", "niah_multiquery", "vt", "kv_uuid"]
LB_COUNTS = {"passage_retrieval_en": 3, "trec": 2, "triviaqa": 2, "hotpotqa": 2, "2wikimqa": 2,
             "musique": 2, "multifieldqa_en": 2, "passage_count": 1, "repobench-p": 2, "samsum": 1}


# v2 sets: LongBench-heavy (~2/3), short-answer subsets first; LongBench-E files add samples.
LB2_COUNTS = {"passage_retrieval_en": 5, "passage_count": 3, "trec": 4, "triviaqa": 4,
              "hotpotqa": 3, "2wikimqa": 3, "musique": 2, "multifieldqa_en": 2, "qasper": 2,
              "repobench-p": 2, "lcc": 1, "samsum": 1}
SYN2_TASKS = ["niah_single", "niah_multikey", "niah_uuid", "niah_name", "niah_multiquery", "kv_uuid"]
LB_PROMPTS["qasper"] = ("You are given a scientific article and a question. Answer the question as concisely as you can, using a single phrase or sentence if possible. If the question cannot be answered based on the information in the article, write \"unanswerable\". If the question is a yes/no question, answer \"yes\", \"no\", or \"unanswerable\". Do not provide any explanation.\n\nArticle: {context}\n\n Answer the question based on the above article as concisely as you can, using a single phrase or sentence if possible. If the question cannot be answered based on the information in the article, write \"unanswerable\". If the question is a yes/no question, answer \"yes\", \"no\", or \"unanswerable\". Do not provide any explanation.\n\nQuestion: {input}\n\nAnswer:", 32)
LB_PROMPTS["lcc"] = ("Please complete the code given below. \n{context}Next line of code:\n", 48)


def build(split, seed, syn_per_task, lb_scale, lb_offset, syn_tasks=None, lb_counts=None):
    rng = random.Random(seed)
    rows = []
    for task in (syn_tasks or SYN_TASKS):
        for j in range(syn_per_task):
            target = rng.choices(LENGTHS, LEN_W)[0]
            for _ in range(5):
                prompt, ans = syn_example(task, rng, target)
                n = n_tokens(prompt)
                if MIN_TOK <= n <= MAX_TOK:
                    break
            rows.append({"id": f"{task}_{j:02d}", "task": task, "prompt": prompt, "answers": ans,
                         "n_tokens": n, "max_new_tokens": 48 if task == "niah_uuid" or task == "kv_uuid" else 32})
    for ds, cnt in (lb_counts or LB_COUNTS).items():
        if lb_scale <= 0:
            break
        cnt = max(1, round(cnt * lb_scale))
        tmpl, mnt = LB_PROMPTS[ds]
        data = [json.loads(l) for l in open(os.path.join(LB, ds + ".jsonl"))]
        e_path = os.path.join(LB, ds + "_e.jsonl")
        if lb_counts is not None and os.path.exists(e_path):
            seen = {d["_id"] for d in data}
            data += [d for d in map(json.loads, open(e_path)) if d["_id"] not in seen]
        # v2: one fixed shuffle per dataset; splits are disjoint by offset
        r2 = random.Random(ds if lb_counts is not None else f"{ds}-{seed}")
        order = list(range(len(data)))
        r2.shuffle(order)
        got = 0
        for idx in order[lb_offset:]:
            ex = data[idx]
            prompt = tmpl.format(context=ex["context"], input=ex["input"])
            n = n_tokens(prompt)
            if not (MIN_TOK <= n <= MAX_TOK):
                continue
            rows.append({"id": f"lb_{ds}_{got:02d}", "task": ds, "prompt": prompt,
                         "answers": ex["answers"], "n_tokens": n, "max_new_tokens": mnt})
            got += 1
            if got >= cnt:
                break
    path = os.path.join(HERE, f"{split}.jsonl")
    with open(path, "w") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    ns = sorted(r["n_tokens"] for r in rows)
    print(f"{split}: {len(rows)} rows, tokens min {ns[0]} median {ns[len(ns)//2]} max {ns[-1]}, "
          f"total {sum(ns)}")


# ---------------------------------------------------------------- LongBench-only v3
LB3_COUNTS = {"passage_retrieval_en": 25, "triviaqa": 25, "hotpotqa": 25, "2wikimqa": 25,
              "musique": 20, "multifieldqa_en": 15, "qasper": 10, "narrativeqa": 10,
              "trec": 5, "passage_count": 5}
LB_PROMPTS["narrativeqa"] = ("You are given a story, which can be either a novel or a movie script, and a question. Answer the question asconcisely as you can, using a single phrase if possible. Do not provide any explanation.\n\nStory: {context}\n\nNow, answer the question based on the story asconcisely as you can, using a single phrase if possible. Do not provide any explanation.\n\nQuestion: {input}\n\nAnswer:", 32)


def build_lb3():
    """dev3 / holdout3: LongBench-v1 + LongBench-E only, disjoint (even/odd of one
    fixed shuffle per dataset), excluding prompts already used in dev/dev2/holdout/holdout2."""
    used = set()
    for f in ("dev", "dev2", "holdout", "holdout2"):
        fp = os.path.join(HERE, f + ".jsonl")
        if os.path.exists(fp):
            used |= {json.loads(l)["prompt"] for l in open(fp)}
    out = {"dev3": [], "holdout3": []}
    for ds, cnt in LB3_COUNTS.items():
        tmpl, mnt = LB_PROMPTS[ds]
        data = [json.loads(l) for l in open(os.path.join(LB, ds + ".jsonl"))]
        e_path = os.path.join(LB, ds + "_e.jsonl")
        if os.path.exists(e_path):
            seen = {d["_id"] for d in data}
            data += [d for d in map(json.loads, open(e_path)) if d["_id"] not in seen]
        random.Random("lb3-" + ds).shuffle(data)
        got = {"dev3": 0, "holdout3": 0}
        turn = 0
        for ex in data:
            if min(got.values()) >= cnt:
                break
            prompt = tmpl.format(context=ex["context"], input=ex["input"])
            if prompt in used:
                continue
            if len(prompt) > 16000 * 6:   # cheap pre-filter before tokenizing
                continue
            n = n_tokens(prompt)
            if not (MIN_TOK <= n <= MAX_TOK):
                continue
            split = ("dev3", "holdout3")[turn % 2]
            if got[split] >= cnt:
                split = ("dev3", "holdout3")[(turn + 1) % 2]
            turn += 1
            out[split].append({"id": f"lb_{ds}_{got[split]:02d}", "task": ds, "prompt": prompt,
                               "answers": ex["answers"], "n_tokens": n, "max_new_tokens": mnt,
                               "lb_id": ex["_id"]})
            got[split] += 1
        print(f"  {ds}: dev3 {got['dev3']} holdout3 {got['holdout3']}", flush=True)
    for split, rows in out.items():
        with open(os.path.join(HERE, split + ".jsonl"), "w") as f:
            for r in rows:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
        ns = sorted(r["n_tokens"] for r in rows)
        print(f"{split}: {len(rows)} rows, tokens min {ns[0]} median {ns[len(ns)//2]} max {ns[-1]}")
    a = {r["lb_id"] for r in out["dev3"]}; b = {r["lb_id"] for r in out["holdout3"]}
    print("dev3/holdout3 overlap:", len(a & b))


# ---------------------------------------------------------------- LongBench-v1 full (English)
LB_PROMPTS["gov_report"] = ("You are given a report by a government agency. Write a one-page summary of the report.\n\nReport:\n{context}\n\nNow, write a one-page summary of the report.\n\nSummary:", 512)
LB_PROMPTS["qmsum"] = ("You are given a meeting transcript and a query containing a question or instruction. Answer the query in one or more sentences.\n\nTranscript:\n{context}\n\nNow, answer the query based on the above meeting transcript in one or more sentences.\n\nQuery: {input}\nAnswer:", 512)
LB_PROMPTS["multi_news"] = ("You are given several news articles. Write a one-page summary of all news.\n\nNews:\n{context}\n\nNow, write a one-page summary of all the news.\n\nSummary:", 512)
# official LongBench dataset2maxlen
LBF_MAXLEN = {"narrativeqa": 128, "qasper": 128, "multifieldqa_en": 64, "hotpotqa": 32, "2wikimqa": 32,
              "musique": 32, "gov_report": 512, "qmsum": 512, "multi_news": 512, "trec": 64,
              "triviaqa": 32, "samsum": 128, "passage_count": 32, "passage_retrieval_en": 32,
              "lcc": 64, "repobench-p": 64}


def build_lbfull():
    """lbfull: every LongBench-v1 (not -E) English sample whose chat-templated prompt has
    4k-16k tokens, official prompt and max length, minus prompts used in dev3 (tuning set)."""
    used = set()
    fp = os.path.join(HERE, "dev3.jsonl")
    if os.path.exists(fp):
        used = {json.loads(l)["lb_id"] for l in open(fp)}
    rows = []
    for ds, mnt in LBF_MAXLEN.items():
        tmpl = LB_PROMPTS[ds][0]
        k = 0
        for line in open(os.path.join(LB, ds + ".jsonl")):
            ex = json.loads(line)
            if ex["_id"] in used:
                continue
            prompt = tmpl.format(context=ex["context"], input=ex["input"])
            if len(prompt) > 16000 * 6:
                continue
            n = n_tokens(prompt)
            if not (MIN_TOK <= n <= MAX_TOK):
                continue
            rows.append({"id": f"lbf_{ds}_{k:03d}", "task": ds, "prompt": prompt,
                         "answers": ex["answers"], "all_classes": ex.get("all_classes"),
                         "n_tokens": n, "max_new_tokens": mnt, "lb_id": ex["_id"]})
            k += 1
        print(f"  {ds}: {k}", flush=True)
    with open(os.path.join(HERE, "lbfull.jsonl"), "w") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    ns = sorted(r["n_tokens"] for r in rows)
    print(f"lbfull: {len(rows)} rows, tokens min {ns[0]} median {ns[len(ns)//2]} max {ns[-1]}")


# LongBench-v1 Chinese tasks: official prompts (config/dataset2prompt.json) and max lengths
LB_PROMPTS["multifieldqa_zh"] = ("阅读以下文字并用中文简短回答：\n\n{context}\n\n现在请基于上面的文章回答下面的问题，只告诉我答案，不要输出任何其他字词。\n\n问题：{input}\n回答：", 64)
LB_PROMPTS["dureader"] = ("请基于给定的文章回答下述问题。\n\n文章：{context}\n\n请基于上述文章回答下面的问题。\n\n问题：{input}\n回答：", 128)
LB_PROMPTS["vcsum"] = ("下面有一段会议记录，请你阅读后，写一段总结，总结会议的内容。\n会议记录：\n{context}\n\n会议总结：", 512)
LB_PROMPTS["lsht"] = ("请判断给定新闻的类别，下面是一些例子。\n\n{context}\n{input}", 64)
LB_PROMPTS["passage_retrieval_zh"] = ("以下是若干段落文字，以及其中一个段落的摘要。请确定给定的摘要出自哪一段。\n\n{context}\n\n下面是一个摘要\n\n{input}\n\n请输入摘要所属段落的编号。答案格式必须是\"段落1\"，\"段落2\"等格式\n\n答案是：", 32)
ZH_TASKS = ["multifieldqa_zh", "dureader", "vcsum", "lsht", "passage_retrieval_zh"]


def build_lbzh():
    """lbzh: every LongBench-v1 Chinese sample with a 4k-16k token chat-templated prompt."""
    rows = []
    for ds in ZH_TASKS:
        tmpl, mnt = LB_PROMPTS[ds]
        k = 0
        for line in open(os.path.join(LB, ds + ".jsonl")):
            ex = json.loads(line)
            prompt = tmpl.format(context=ex["context"], input=ex["input"])
            n = n_tokens(prompt)
            if not (MIN_TOK <= n <= MAX_TOK):
                continue
            rows.append({"id": f"lbz_{ds}_{k:03d}", "task": ds, "prompt": prompt,
                         "answers": ex["answers"], "all_classes": ex.get("all_classes"),
                         "n_tokens": n, "max_new_tokens": mnt, "lb_id": ex["_id"]})
            k += 1
        print(f"  {ds}: {k}", flush=True)
    with open(os.path.join(HERE, "lbzh.jsonl"), "w") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    print(f"lbzh: {len(rows)} rows")


if __name__ == "__main__":
    import sys
    splits = sys.argv[1:] or ["dev", "holdout"]
    if splits == ["lbzh"]:
        build_lbzh(); sys.exit(0)
    if splits not in (["lb3"], ["lbfull"]):
        SENTS, SLENS = load_sentences()
    if "dev" in splits:
        build("dev", 0, syn_per_task=3, lb_scale=1.0, lb_offset=0)
    if "holdout" in splits:
        build("holdout", 1, syn_per_task=2, lb_scale=1.0, lb_offset=100)
    if "dev2" in splits:
        build("dev2", 10, syn_per_task=3, lb_scale=1.0, lb_offset=0,
              syn_tasks=SYN2_TASKS, lb_counts=LB2_COUNTS)
    if "holdout2" in splits:  # disjoint LongBench samples via offset
        build("holdout2", 11, syn_per_task=2, lb_scale=0.8, lb_offset=60,
              syn_tasks=SYN2_TASKS, lb_counts=LB2_COUNTS)
    if "lb3" in splits:
        build_lb3()
    if "lbfull" in splits:
        build_lbfull()
    if "calib" in splits:  # calibration only: synthetic, separate seed, no LongBench
        build("calib", 2, syn_per_task=12, lb_scale=0, lb_offset=0,
              syn_tasks=["niah_single", "niah_multikey", "niah_uuid", "niah_name",
                         "niah_multiquery", "kv_uuid"])
