"""Freeze a diagnostic train split. No gold label columns are requested here."""

import hashlib
import json
import random
from collections import defaultdict
from pathlib import Path

import pyarrow.parquet as pq
from fd import f

HERE = Path(__file__).resolve().parent
WORK = f.WORK / "fusion200"
FILE = WORK / "quality-train.parquet"
DIGEST = "18609d4ef874d3ae041cf7ef6a69b64819e45c01ccc8993d5896500c46c81a5f"


def sha(data):
    return hashlib.sha256(data).hexdigest()


def norm(s):
    return " ".join(s.casefold().split())


def hash_text(s):
    return sha(norm(s).encode())


def read(path):
    return json.loads(path.read_bytes())


def bucket(job):
    out = WORK / str(job)
    out.mkdir(exist_ok=True, parents=True)
    return out


def source():
    assert sha(FILE.read_bytes()) == DIGEST
    return pq.read_table(
        FILE,
        columns=["article_id", "article", "question", "question_unique_id", "options"],
    )


def forbid():
    p = read(HERE.parent / "fresh174/results/plan.json")
    docs = {x["body"] for x in p["rows"]}
    questions = {x["qid"] for x in p["rows"] if x["task"] == "quality"}
    identifiers = {x["doc"] for x in p["rows"] if x["task"] == "quality"}
    for split in ("dev", "validation"):
        docs.update(
            x["context_sha256"] for x in read(HERE.parent / "fixed" / (split + ".json"))
        )
    return docs, questions, identifiers


def prompts(tok):
    start, end = tok.apply_chat_template(
        [{"role": "user", "content": "TEXT"}],
        tokenize=False,
        add_generation_prompt=True,
        enable_thinking=False,
    ).split("TEXT")

    def encode(s):
        return tok.encode(s, add_special_tokens=False)

    def prefix(article):
        return encode(start + article.strip())

    def suffix(tab, i, order, style):
        question = tab["question"][i].as_py().strip()
        options = tab["options"][i].as_py()
        labels = "\n".join(
            f"{l}. {options[j].strip()}" for l, j in zip("ABCD", order, strict=True)
        )
        if style == 0:
            msg = (
                "\n\nUse the text above to answer the following question. Respond with a single option letter.\n"
                + question
                + "\n"
                + labels
            )
        else:
            msg = (
                "\n\n"
                + question
                + "\n"
                + labels
                + "\nGive just the letter of the best answer (A, B, C or D)."
            )
        return encode(msg + end)

    return prefix, suffix


def make():
    tab = source()
    docs, questions, identifiers = forbid()
    tok = f.tokenizer()
    prefix, suffix = prompts(tok)
    group = defaultdict(list)
    for i, key in enumerate(tab["article_id"].to_pylist()):
        group[key].append(i)
    rng = random.Random(918732)
    rows = []
    duplicates = 0
    for name, index in sorted(group.items()):
        text = tab["article"][index[0]].as_py()
        body = hash_text(text)
        if (
            body in docs
            or sha(text.strip().encode()) in docs
            or "q" + str(name) in identifiers
        ):
            duplicates += 1
            continue
        seq = prefix(text)
        if not 4096 <= len(seq) < 16384:
            continue
        valid = []
        rng.shuffle(index)
        for i in index:
            qid = tab["question_unique_id"][i].as_py()
            if qid in questions:
                continue
            if norm(tab["question"][i].as_py()) in norm(text):
                continue
            assert hash_text(tab["article"][i].as_py()) == body
            order = list(range(4))
            rng.shuffle(order)
            style = len(valid) % 2
            s = suffix(tab, i, order, style)
            if len(seq) + len(s) > 16384:
                continue
            valid.append([i, order, style, len(s)])
            questions.add(qid)
            if len(valid) == 10:
                break
        if len(valid) < 2:
            continue
        rows.append({"body": body, "n": len(seq), "queries": valid})
        docs.add(body)
    weights = [0] * 16
    for row in sorted(rows, key=lambda r: -r["n"] - 480 * len(r["queries"])):
        sh = weights.index(min(weights))
        row["shard"] = sh
        weights[sh] += row["n"] + 480 * len(row["queries"])
    summary = {
        "job": f.job,
        "source": DIGEST,
        "articles": len(rows),
        "questions": sum(len(r["queries"]) for r in rows),
        "excluded": duplicates,
        "shards": [sum(x["shard"] == i for x in rows) for i in range(16)],
    }
    print(summary)
    assert min(summary["shards"]) > 0
    with (HERE / "training.json").open("x") as f1:
        f1.write(json.dumps({"summary": summary, "rows": rows}, indent=1) + "\n")
    print(sha((HERE / "training.json").read_bytes()))


def examples(tok):
    tab = source()
    manifest = read(HERE / "training.json")
    docs, qids, aids = forbid()
    prefix, suffix = prompts(tok)
    for r in manifest["rows"]:
        if r["shard"] != f.shard:
            continue
        index = r["queries"][0][0]
        body = tab["article"][index].as_py()
        assert (
            r["body"] == hash_text(body)
            and r["body"] not in docs
            and sha(body.strip().encode()) not in docs
        )
        p = prefix(body)
        assert len(p) == r["n"]
        items = []
        for i, order, style, n in r["queries"]:
            assert tab["question_unique_id"][i].as_py() not in qids
            assert "q" + str(tab["article_id"][i].as_py()) not in aids
            s = suffix(tab, i, order, style)
            assert n == len(s)
            items.append((i, style, s))
        yield r["body"], p, items


if __name__ == "__main__":
    make()
