"""Calibration articles disjoint from both development sets. No label column."""

import hashlib
import json
import random
from collections import defaultdict
from pathlib import Path

import pyarrow.parquet as pq
from common import WORK

HERE = Path(__file__).resolve().parent
DATA = WORK / "response175"


def examples(tok, shard, count, seed=412031):
    file = DATA / "race-2fec9fd81f1dc971569a9b729c43f2f0e6436637.parquet"
    assert (
        hashlib.sha256(file.read_bytes()).hexdigest()
        == "ea4766ae684939d67e115c0abe7cbe803c198eef77ecfa8557b0d0f32cdbe58d"
    )

    def enc(t):
        return tok.encode(t, add_special_tokens=False)

    head, tail = tok.apply_chat_template(
        [{"role": "user", "content": "BODY"}],
        tokenize=False,
        add_generation_prompt=True,
        enable_thinking=False,
    ).split("BODY")
    tab = pq.read_table(file, columns=["article", "question", "options"])
    idx = {
        i
        for r in json.loads((HERE / "results/race.json").read_bytes())
        for i in r["article_rows"]
    }

    def norm(s):
        return " ".join(s.casefold().split())

    docs = tab["article"].to_pylist()
    exclusion = {norm(docs[i]) for i in idx}
    pool = defaultdict(list)
    for i, d in enumerate(docs):
        if len(d) > 770 and norm(d) not in exclusion:
            pool[norm(d)].append(i)
    corpus = list(pool)
    random.Random(seed).shuffle(corpus)
    corpus = corpus[shard::16]
    rng = random.Random(11311 + shard)
    for j in range(count):
        prefix = enc(head)
        pick = []
        while len(prefix) < [4200, 5300, 6500, 7700][j % 4]:
            idx = rng.choice(pool[corpus.pop()])
            pick.append(idx)
            prefix += enc(f"\n\nSection {len(pick)}\n" + docs[idx])
        suf = []
        for m, i in enumerate(rng.sample(range(len(pick)), 5)):
            r = tab.slice(pick[i], 1).to_pylist()[0]
            choice = r["options"].copy()
            rng.shuffle(choice)
            options = "\n".join(c + ". " + s for c, s in zip("ABCD", choice))
            instruction = [
                "Which option is correct? Return its letter.",
                "Respond with the best choice, giving only its label.",
                "Give only the answer.",
                "Explain in one sentence.",
                "",
            ][m]
            query = f"\n\nRegarding section {i + 1}:\n{r['question']}\n{options}\n{instruction}"
            if m == 4:
                query = f"\n\nWhat is the main point of section {i + 1}? Be precise."
            if m == 3:
                query = (
                    f"\n\nIn section {i + 1}, {r['question']}\nGive a concise answer."
                )
            suf.append(enc(query + tail))
        yield prefix, suf
