"""Count repeated RULER templates without retrieving references or printing text."""

import json
import re
from collections import Counter

import pyarrow.parquet as pq
from plan import LEAD
from protocol import HERE, SOURCE, parquet

rows = json.loads((HERE / "results/initial/plan.json").read_text())["rows"]
counts = Counter()
for b in SOURCE:
    table = pq.read_table(
        parquet(b), columns=["context", "task", "question", "answer_prefix"]
    )
    for r in rows:
        if r["bucket"] != b:
            continue
        x = table.slice(r["index"], 1).to_pylist()[0]
        kind = x["task"].split("_")[0]
        body = re.sub("^" + LEAD[kind], "", x["context"].strip(), count=1).strip()
        question = x["question"].strip()
        ans = x["answer_prefix"].strip()
        cnt = body.count(question)
        counts[
            (
                kind,
                cnt,
                body.count(ans),
                body.count("Question:"),
                body.count("Answer:"),
                len(re.findall(LEAD[kind], body)),
                body.count("What is the special magic"),
                body.count("What are all the special magic"),
            )
        ] += 1
        if question in " ".join(body.split()) or cnt:
            pos = [m.start() for m in re.finditer(re.escape(question), body)]
            print(
                "overlap",
                x["task"],
                b,
                r["index"],
                "chars",
                len(body),
                "positions",
                pos[:8],
                "q len",
                len(question),
                "prefix len",
                len(ans),
                "newlines",
                body.count("\n\n"),
                "paragraph lengths",
                [len(p) for p in body.split("\n\n")[:15]],
            )
print("kind, question, answer_prefix, Question:, Answer:, lead, single, all counts")
for pair, num in counts.items():
    print(pair, num)
