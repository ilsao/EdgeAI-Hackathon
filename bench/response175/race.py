"""RACE-high train only. Create disjoint article packs and immutable development questions."""

import hashlib
import json
import random
from collections import defaultdict
from pathlib import Path

import pyarrow.parquet as pq
import torch
from common import WORK, tokenizer

HERE = Path(__file__).resolve().parent
DATA = WORK / "response175"
file = DATA / "race-2fec9fd81f1dc971569a9b729c43f2f0e6436637.parquet"
assert (
    hashlib.sha256(file.read_bytes()).hexdigest()
    == "ea4766ae684939d67e115c0abe7cbe803c198eef77ecfa8557b0d0f32cdbe58d"
)
rng = random.Random(9317324)
tok = tokenizer()


def enc(text):
    return tok.encode(text, add_special_tokens=False)


head, tail = tok.apply_chat_template(
    [{"role": "user", "content": "BODY"}],
    tokenize=False,
    add_generation_prompt=True,
    enable_thinking=False,
).split("BODY")
tab = pq.read_table(file, columns=["article", "question", "options", "answer"])
arts = defaultdict(list)
for i, b in enumerate(tab["article"].to_pylist()):
    if len(b) > 650:
        arts[b].append(i)
pool = list(arts)
rng.shuffle(pool)
meta = []
for ix in range(240):
    target = [4500, 5400, 6800, 8500, 10900][ix // 16 % 5]
    prefix = enc(head)
    indices = []
    while len(prefix) < target:
        b = pool.pop()
        idx = rng.choice(arts[b])
        indices.append(idx)
        prefix.extend(enc(f"\n\nArticle {len(indices)}\n" + b.strip()))
    assert 4096 <= len(prefix) < 15500 and len(indices) >= 5
    obj = []
    for j, i in enumerate(rng.sample(range(len(indices)), 5)):
        r = tab.slice(indices[i], 1).to_pylist()[0]
        assert len(r["options"]) == 4 and r["answer"] in ("A", "B", "C", "D")
        options = "\n".join(
            c + ") " + t for c, t in zip("ABCD", r["options"], strict=True)
        )
        task = (
            f"\n\nUse article {i + 1} to solve this item.\n{r['question']}\n{options}"
        )
        style = [
            "Choose one option. Answer with a single uppercase letter, without explanation.",
            "Give just the letter of the right choice.",
            "Return the correct answer as a letter only.",
        ][(ix + j) % 3]
        s = enc(task + "\n" + style + tail)
        assert len(s) + len(prefix) <= 16384
        obj.append((s, r["answer"]))
    meta.append(
        {"dev": ix, "n": len(prefix), "article_rows": indices, "shard": ix % 16}
    )
    torch.save(torch.tensor(prefix), DATA / f"prefix{ix}.pt")
    torch.save(obj, DATA / f"dev{ix}.pt")
print(
    "packs",
    len(meta),
    "articles",
    sum(len(r["article_rows"]) for r in meta),
    "range",
    min(r["n"] for r in meta),
    max(r["n"] for r in meta),
)
(HERE / "results/race.json").write_text(json.dumps(meta, indent=2) + "\n")
