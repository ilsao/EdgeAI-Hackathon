"""Freeze new question IDs, token hashes and lengths without loading test labels."""

import json
import random
from collections import Counter, defaultdict

import pyarrow.parquet as pq
from common import tokenizer
from plan import split
from protocol import REV, SOURCE, pack, parquet
from settings import HERE, JOB, QFILE, QHASH, QREV, STORE, WORK, norm, read, sha, verify

seed = 202612122001
rng = random.Random(seed)
folder = STORE / JOB
folder.mkdir()
locks = verify()
tok = tokenizer()
header, end = tok.apply_chat_template(
    [{"role": "user", "content": "TEXT"}],
    tokenize=False,
    add_generation_prompt=True,
    enable_thinking=False,
).split("TEXT")


def hash_text(text):
    return sha(norm(text).encode())


def ids(s):
    return tok.encode(s, add_special_tokens=False)


docs = set()
known_questions = set()
for path in sorted((WORK / "data").glob("*.jsonl")):
    with path.open() as stream:
        for line in stream:
            data = json.loads(line)
            docs.add(hash_text(data["context"]))
            if data.get("input"):
                known_questions.add(hash_text(data["input"]))
old = set()
for version in ("plan.json", "initial/plan.json"):
    old.update(
        (r["bucket"], r["index"])
        for r in read(HERE.parent / "ruler/results" / version)["rows"]
    )
tables = {}
for b in SOURCE:
    tab = pq.read_table(
        parquet(b),
        columns=["task", "context", "question", "answer_prefix", "max_new_tokens"],
    )
    tables[b] = tab
    for bucket, i in old:
        if bucket != b:
            continue
        row = tab.slice(i, 1).to_pylist()[0]
        for initial in (False, True):
            try:
                docs.add(hash_text(split(row, initial=initial)[0]))
            except AssertionError:
                assert not initial
        if row["task"].startswith("qa_"):
            known_questions.add(hash_text(row["question"].split("Question:")[-1]))
            known_questions.add(hash_text(row["question"]))
prior = set(docs)
prior_questions = set(known_questions)


def item(key, task, doc, body, prefix, suffix, limit, index, bucket):
    assert 4096 <= len(prefix) < len(prefix) + len(suffix) <= 16384
    row = {
        "id": key,
        "task": task,
        "doc": doc,
        "body": hash_text(body),
        "cut": len(prefix),
        "length": len(prefix) + len(suffix),
        "limit": limit,
        "index": index,
        "bucket": bucket,
    }
    for field, t in (("prefix", prefix), ("suffix", suffix)):
        buf = pack(t)
        path = folder / ((doc if field == "prefix" else key) + "." + field)
        if path.exists():
            assert path.read_bytes() == buf
        else:
            path.write_bytes(buf)
        row[field + "_sha256"] = sha(buf)
    return row


assert sha(QFILE.read_bytes()) == QHASH
table = pq.read_table(
    QFILE,
    columns=["article", "article_id", "question", "question_unique_id", "options"],
)
pool = defaultdict(list)
for i, a in enumerate(table["article_id"].to_pylist()):
    pool[a].append(i)
qrows = []
eligible = 0
skipped = Counter()
for aid, indices in sorted(pool.items()):
    article = table["article"][indices[0]].as_py().strip()
    doc = "q" + str(aid)
    bh = hash_text(article)
    if bh in docs:
        skipped["duplicate"] += 1
        continue
    prefix = ids(header + article)
    if not 4096 <= len(prefix) < 16384:
        skipped["article_length"] += 1
        continue
    rng.shuffle(indices)
    count = 0
    for idx in indices:
        x = table.slice(idx, 1).to_pylist()[0]
        assert hash_text(x["article"]) == bh and len(x["options"]) == 4
        question = x["question"].strip()
        if hash_text(question) in known_questions or norm(question) in norm(article):
            continue
        options = "\n".join(
            f"{letter}. {s.strip()}"
            for letter, s in zip("ABCD", x["options"], strict=True)
        )
        suffix = ids(
            "\n\nBased on the passage, answer this multiple-choice question. Reply with only the letter A, B, C, or D.\n\n"
            + question
            + "\n"
            + options
            + end
        )
        if len(prefix) + len(suffix) > 16384:
            continue
        row = item("q-" + str(idx), "quality", doc, article, prefix, suffix, 8, idx, 0)
        row["qid"] = x["question_unique_id"]
        qrows.append(row)
        known_questions.add(hash_text(question))
        count += 1
        if count == 4:
            break
    if count:
        eligible += 1
        docs.add(bh)
    else:
        skipped["no_eligible_question"] += 1
print("QuALITY", len(pool), eligible, len(qrows), skipped)
assert qrows and len({r["qid"] for r in qrows}) == len(qrows)
groups = defaultdict(lambda: defaultdict(list))
for b, tab in tables.items():
    for i, t in enumerate(tab["task"].to_pylist()):
        if (b, i) not in old:
            groups[t][b].append(i)
assert len(groups) == 13
rrows = []
for task, pools in sorted(groups.items()):
    batches = sorted(pools)
    rng.shuffle(batches)
    for pool_ids in pools.values():
        rng.shuffle(pool_ids)
    quota = 6 if task.startswith("niah_") else 16
    count = 0
    while count < quota:
        assert any(pools.values()), task
        for b in batches:
            if count >= quota:
                break
            while pools[b]:
                idx = pools[b].pop()
                x = tables[b].slice(idx, 1).to_pylist()[0]
                assert (b, idx) not in old and x["task"] == task
                try:
                    body, request = split(x)
                except AssertionError:
                    continue
                if hash_text(body) in docs or norm(x["question"]) in norm(body):
                    continue
                qhash = hash_text(x["question"].split("Question:")[-1])
                if task.startswith("qa_") and (
                    qhash in known_questions
                    or hash_text(x["question"]) in known_questions
                ):
                    continue
                prefix = ids(header + body)
                suffix = ids("\n\n" + request + end + x["answer_prefix"])
                if not 4096 <= len(prefix) < len(prefix) + len(suffix) <= 16384:
                    continue
                key = f"r{b}-{idx}"
                rrows.append(
                    item(
                        key,
                        task,
                        key,
                        body,
                        prefix,
                        suffix,
                        x["max_new_tokens"],
                        idx,
                        b,
                    )
                )
                count += 1
                docs.add(hash_text(body))
                if task.startswith("qa_"):
                    known_questions.add(qhash)
                break
print("RULER", len(rrows), Counter(r["task"] for r in rrows))
assert len(rrows) == 128
rows = qrows + rrows
assert len({r["body"] for r in rows}) == 128 + eligible
assert not {r["body"] for r in rows} & prior
assert len({r["id"] for r in rows}) == len(rows)
bydoc = defaultdict(list)
for r in rows:
    bydoc[r["doc"]].append(r)
load = [0.0] * 16


def cost(block):
    n = block[0]["cut"]
    return (0.00055 * n + 1.1) * (
        1 + len(block) if block[0]["bucket"] == 0 else 1
    ) + 0.043 * sum(r["limit"] for r in block)


for block in sorted(bydoc.values(), key=cost, reverse=True):
    shard = load.index(min(load))
    for r in block:
        r["shard"] = shard
    load[shard] += cost(block)
print(
    "length range",
    [(min(r[k] for r in rows), max(r[k] for r in rows)) for k in ("cut", "length")],
)
payload = {
    "plan": JOB,
    "seed": seed,
    "models": locks,
    "quality_revision": QREV,
    "quality_sha256": QHASH,
    "ruler_revision": REV,
    "ruler_sha256": SOURCE,
    "prior_ruler_ids": len(old),
    "prior_contexts": len(prior),
    "prior_questions": len(prior_questions),
    "identical_contexts": 0,
    "quality_articles": len(pool),
    "eligible_articles": eligible,
    "skipped_articles": dict(skipped),
    "rows": rows,
}
blob = (json.dumps(payload, indent=2) + "\n").encode()
(folder / "plan.json").write_bytes(blob)
(HERE / "results" / "plan.json").write_bytes(blob)
print("sha256", sha(blob))
