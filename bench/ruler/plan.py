"""Freeze a balanced sample before inference. Never request the label column."""

import json
import os
import random
import re
import sys
from collections import Counter, defaultdict

import pyarrow.parquet as pq
from protocol import HERE, LOCK, REV, SOURCE, STORE, pack, parquet, sha, verify_codec

sys.path.insert(0, str(HERE.parent))
from common import tokenizer

SEED = 20261212
LEAD = {
    "niah": r"(?:A|Some) special magic (?:numbers?|uuids?) (?:is|are) hidden within the following text\. Make sure to memorize it\. I will quiz you about the (?:numbers?|uuids?) afterwards\.",
    "vt": r"Memorize and track the chain\(s\) of variable assignment hidden in the following text\.",
    "cwe": r"Below is a numbered list of words\. In these words, some appear more often than others\. Memorize the ones that appear most often\.",
    "fwe": r"Read the following coded text and track the frequency of each coded word\. Find the three most frequently appeared coded words\.",
    "qa": r"Answer the question based on the given documents\. Only give me the answer and do not output any other words\.\s+The following are given documents\.",
}


def split(row, *, initial=False):
    kind = row["task"].split("_")[0]
    context = row["context"].strip()
    prompts = list(re.finditer(LEAD[kind], context))
    assert (
        len(prompts) == (2 if kind in {"cwe", "vt"} else 1) and prompts[0].start() == 0
    ), kind
    # The first prompt in CWE/VT introduces a solved example. Only keep the
    # article that follows the final occurrence of the task header.
    head = prompts[0] if initial else prompts[-1]
    body = context[head.end() :].strip()
    request = row["question"].strip()
    assert body and request and row["answer_prefix"].strip()
    if not initial:
        assert " ".join(request.split()) not in " ".join(body.split())
        assert not re.search(LEAD[kind], body)
        if kind in {"cwe", "vt"}:
            assert "Question:" not in body and "Answer:" not in body
    # QA already repeats the instruction immediately before its question.
    if kind == "qa":
        assert request.startswith("Answer the question based on the given documents.")
    else:
        after = (
            head[0]
            .replace("the following", "the preceding")
            .replace("Below is", "Above is")
        )
        request = after + "\n\n" + request
    return body, request


def main():
    assert sys.argv[1:] in ([], ["--initial"])
    initial = bool(sys.argv[1:])
    verify_codec()
    tok = tokenizer()
    header, end = tok.apply_chat_template(
        [{"role": "user", "content": "CONTENT"}],
        tokenize=False,
        add_generation_prompt=True,
        enable_thinking=False,
    ).split("CONTENT")
    groups = defaultdict(lambda: defaultdict(list))
    tables = {}
    for bucket in SOURCE:
        table = pq.read_table(
            parquet(bucket),
            columns=["task", "context", "question", "answer_prefix", "max_new_tokens"],
        )
        tables[bucket] = table
        for i, task in enumerate(table["task"].to_pylist()):
            groups[task][bucket].append(i)
    tasks = sorted(groups)
    assert len(tasks) == 13
    rng = random.Random(SEED)
    rng.shuffle(tasks)
    seen, rows = set(), []
    folder = STORE / os.environ["SLURM_ARRAY_JOB_ID"]
    folder.mkdir()
    for t, task in enumerate(tasks):
        pools = groups[task]
        buckets = sorted(pools)
        rng.shuffle(buckets)
        for pool in pools.values():
            assert len(pool) == 500
            rng.shuffle(pool)
        count = 0
        quota = 9 + int(t < 11)
        # Cycle through source buckets. Exhaust a bucket only when no row fits.
        while count < quota:
            assert any(pools.values()), task
            for b in buckets:
                while pools[b] and count < quota:
                    i = pools[b].pop()
                    source = tables[b].slice(i, 1).to_pylist()[0]
                    body, request = split(source, initial=initial)
                    digest = sha(" ".join(body.split()).encode())
                    if digest in seen:
                        continue
                    prefix = tok.encode(header + body, add_special_tokens=False)
                    if not 4096 <= len(prefix) < 16384:
                        continue
                    suffix = tok.encode(
                        "\n\n" + request + end + source["answer_prefix"],
                        add_special_tokens=False,
                    )
                    if len(prefix) + len(suffix) > 16384:
                        continue
                    seen.add(digest)
                    count += 1
                    rid = f"{b}-{i}"
                    row = {
                        "id": rid,
                        "task": task,
                        "bucket": b,
                        "index": i,
                        "context_sha256": digest,
                        "cut": len(prefix),
                        "length": len(prefix) + len(suffix),
                        "limit": source["max_new_tokens"],
                    }
                    for name, ids in (("prefix", prefix), ("suffix", suffix)):
                        data = pack(ids)
                        (folder / f"{rid}.{name}").write_bytes(data)
                        row[name + "_sha256"] = sha(data)
                    rows.append(row)
                    break
        print(task, count, Counter(r["bucket"] for r in rows if r["task"] == task))
    assert len(rows) == len(seen) == len({r["prefix_sha256"] for r in rows}) == 128
    loads = [0.0] * 16
    counts = [0] * 16

    def cost(r):
        return 0.016 * r["cut"] + r["length"] - r["cut"] + r["limit"] * 0.7

    for r in sorted(rows, key=cost, reverse=True):
        s = min((s for s in range(16) if counts[s] < 8), key=loads.__getitem__)
        r["shard"] = s
        counts[s] += 1
        loads[s] += cost(r)
    payload = (
        json.dumps(
            {
                "seed": SEED,
                "revision": REV,
                "source": SOURCE,
                "lock": LOCK,
                "rows": rows,
            },
            indent=2,
        )
        + "\n"
    )
    if not initial:
        previous = json.loads((HERE / "results/initial/plan.json").read_text())["rows"]
        before = {r["id"]: r for r in previous}
        assert sum(r["id"] in before for r in rows) >= 124
        same = [r for r in rows if r["task"] not in {"vt", "cwe"}]
        assert len(same) == 109
        for r in same:
            assert all(before[r["id"]][k] == v for k, v in r.items() if k != "shard")
        print("new IDs", sorted({r["id"] for r in rows} - before.keys()))
        print("excluded IDs", sorted(before.keys() - {r["id"] for r in rows}))
    (folder / "plan.json").write_text(payload)
    print(
        "plan",
        sha(payload.encode()),
        len(rows),
        min(r["cut"] for r in rows),
        max(r["length"] for r in rows),
    )


if __name__ == "__main__":
    main()
