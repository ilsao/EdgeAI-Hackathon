"""Freeze a fresh OJ proxy. The compressor never receives split or grading data."""

import hashlib
import itertools
import json
import os
import random
import re
import struct
from collections import Counter, defaultdict

import pyarrow.parquet as pq
from common import tokenizer
from config import (
    BINS,
    DATA,
    GROUPS,
    HERE,
    OBSERVED,
    PARTS,
    WORK,
    locks,
    save,
    sha,
    sources,
)
from synthetic import make

SEED = 20261213191
SIZES = ((4608, 7600), (8460, 11550), (12510, 15450))


def norm(text):
    return " ".join(re.findall(r"\w+", text.casefold()))


def fp(text):
    return hashlib.sha256(norm(text).encode()).hexdigest()


def names(x, field):
    return x[field] if isinstance(x, dict) else [p[field] for p in x]


def old_questions():
    old = set()
    for path in sorted((WORK / "data").glob("*.jsonl")):
        with path.open() as stream:
            for line in stream:
                old.add(fp(json.loads(line)["input"]))
    for path in sorted((WORK / "ruler").glob("*/*.parquet")):
        for q in pq.read_table(path, columns=["question"])["question"].to_pylist():
            old.add(fp(q))
            old.add(fp(q.split("Question:")[-1]))
    return old


def material(paths):
    old = old_questions()
    seen = set(old)
    rng = random.Random(SEED)
    articles = defaultdict(dict)
    for row in pq.read_table(paths["squad"]).to_pylist():
        articles[row["title"]].setdefault(row["context"], []).append(row)
    titles = sorted(articles)
    rng.shuffle(titles)
    pool = {s: defaultdict(list) for s in PARTS}
    fillers = defaultdict(list)
    assigned, evidence = set(), set()
    owner = {}
    # Whole source titles, including fillers, belong to exactly one split.
    labels = [s for s, n in PARTS.items() for _ in range(n)]
    for i, title in enumerate(titles):
        split = labels[i % len(labels)]
        entries = list(articles[title].items())
        rng.shuffle(entries)
        for text, candidates in entries:
            key = fp(text)
            if key in owner or len(text) < 150:
                continue
            owner[key] = split
            body = title.replace("_", " ") + "\n" + text
            picked = False
            if (
                title not in assigned
                and len(pool[split]["single"]) < PARTS[split] * GROUPS["single"]
            ):
                rng.shuffle(candidates)
                for rec in candidates:
                    q = rec["question"]
                    a = rec["answers"]["text"]
                    if (
                        fp(q) in seen
                        or not a
                        or any(not r.strip() or len(r) > 72 for r in a)
                    ):
                        continue
                    if any(norm(r) in norm(q) for r in a):
                        continue
                    seen.add(fp(q))
                    pool[split]["single"].append(([body], q, a))
                    assigned.add(title)
                    evidence.add(key)
                    picked = True
                    break
            if not picked:
                fillers[split].append(body)
    # The earlier RACE material was high/train. Reject duplicate source passages too.
    prior = next((WORK / "response175").glob("race-*.parquet"))
    previous = {
        fp(x) for x in pq.read_table(prior, columns=["article"])["article"].to_pylist()
    }
    race = pq.read_table(paths["race"]).to_pylist()
    rng.shuffle(race)
    for row in race:
        h, q = fp(row["article"]), row["question"]
        if h in previous or h in owner or fp(q) in seen or len(row["article"]) < 300:
            continue
        split = next(
            (s for s, n in PARTS.items() if len(pool[s]["mc"]) < n * GROUPS["mc"]), None
        )
        if split is None:
            break
        opts = row["options"]
        assert len(opts) == 4 and row["answer"] in list("ABCD")
        text = q + "\n" + "\n".join(f"{k}. {v}" for k, v in zip("ABCD", opts))
        pool[split]["mc"].append(([row["article"]], text, [row["answer"]]))
        owner[h] = split
        seen.add(fp(q))
        evidence.add(h)
    # Hotpot train documents must not repeat across questions or splits.
    todo = [s for s, n in PARTS.items() for _ in range(n * GROUPS["multi"])]
    rng.shuffle(todo)
    for batch in pq.ParquetFile(paths["hotpot"]).iter_batches(batch_size=2048):
        records = batch.to_pylist()
        rng.shuffle(records)
        for row in records:
            if not todo:
                break
            q = row["question"]
            a = row["answer"].strip()
            if fp(q) in seen or not a or len(a) > 72 or norm(a) in norm(q):
                continue
            ctx = row["context"]
            titles, sentences = names(ctx, "title"), names(ctx, "sentences")
            support = set(names(row["supporting_facts"], "title"))
            if not 2 <= len(support) or not support.issubset(titles):
                continue
            bodies = ["".join(lines) for lines in sentences]
            keys = {fp(b) for b in bodies}
            if (
                keys.intersection(owner)
                or len(keys) != len(bodies)
                or sum(map(len, bodies)) > 11000
            ):
                continue
            split = todo.pop()
            blocks = [t + "\n" + b for t, b in zip(titles, bodies, strict=True)]
            rng.shuffle(blocks)
            pool[split]["multi"].append((blocks, q, [a]))
            seen.add(fp(q))
            evidence.update(keys)
            owner.update(dict.fromkeys(keys, split))
        if not todo:
            break
    assert not todo
    for split, n in PARTS.items():
        for kind in ("single", "multi", "mc"):
            assert len(pool[split][kind]) == n * GROUPS[kind], (
                split,
                kind,
                len(pool[split][kind]),
            )
    print(
        "Material checked",
        len(old),
        len(evidence),
        {k: len(v) for k, v in fillers.items()},
    )
    return pool, fillers, seen, len(old)


def prepare():
    paths = sources()
    model_hash = locks()
    pool, fillers, seen, excluded = material(paths)
    tok = tokenizer()
    prefix, end = tok.apply_chat_template(
        [{"role": "user", "content": "CONTENT"}],
        tokenize=False,
        add_generation_prompt=True,
        enable_thinking=False,
    ).split("CONTENT")

    def encode(text):
        return tok.encode(text, add_special_tokens=False)

    lead = encode(prefix)

    def section(text):
        return encode("\n\n---\n" + text.strip())

    audit = {
        "seed": SEED,
        "job": os.environ["SLURM_ARRAY_JOB_ID"],
        "old_questions": excluded,
        "sources": {k: sha(p) for k, p in paths.items()},
        "submission": model_hash,
        "observations": OBSERVED,
        "splits": {},
        "builder": {
            x: sha(HERE / x) for x in ("prepare.py", "config.py", "synthetic.py")
        },
    }
    fingerprints = set()
    serial = 0
    for split, mult in PARTS.items():
        blocks = [section(text) for text in fillers[split]]
        blocks = [z for z in blocks if len(z) <= 450]
        assert len(blocks) > 300
        plan = []
        loc = DATA / split
        loc.mkdir(exist_ok=True)
        for j, (kind, num) in enumerate(GROUPS.items()):
            for i in range(num * mult):
                serial += 1
                rng = random.Random(SEED * 10000 + serial)
                b = (i + j) % 3
                low, high = SIZES[b]
                target = rng.randint(low, high)
                if kind in pool[split]:
                    docs, q, answers = pool[split][kind][i]
                else:
                    for attempt in range(30):
                        try:
                            docs, q, a = make(kind, i, rng, target)
                        except ValueError:
                            continue
                        if (
                            fp(q) not in seen
                            and sum(len(section(z)) for z in docs) < target - 100
                        ):
                            break
                    else:
                        raise ValueError((split, kind, i))
                    seen.add(fp(q))
                    answers = [a]
                instruction = (
                    "Reply with only the letter of the correct option."
                    if kind == "mc"
                    else "Return only the shortest answer supported by the documents. No explanation."
                )
                tail = encode("\n\n" + instruction + "\n\n" + q + end)
                docs = list(map(section, docs))
                space = target - len(lead) - sum(map(len, docs))
                assert space >= 0, (kind, i, space)
                prose = []
                for ix in rng.sample(range(len(blocks)), min(len(blocks), 350)):
                    if len(blocks[ix]) <= space:
                        prose.append(blocks[ix])
                        space -= len(blocks[ix])
                    if space < 75:
                        break
                places = set(rng.sample(range(len(docs) + len(prose)), len(docs)))
                doc = iter(docs)
                fill = iter(prose)
                body = lead + list(
                    itertools.chain.from_iterable(
                        next(doc) if j in places else next(fill)
                        for j in range(len(docs) + len(prose))
                    )
                )
                ids = body + tail
                assert 4096 <= len(body) < len(ids) <= 16384, (
                    kind,
                    len(body),
                    len(ids),
                )
                assert (len(body) - 4096) // 4096 == (len(ids) - 4096) // 4096 == b
                raw = struct.pack(f"<{len(ids)}I", *ids)
                digest = hashlib.sha256(raw).hexdigest()
                doc_hash = hashlib.sha256(raw[: len(body) * 4]).hexdigest()
                assert doc_hash not in fingerprints
                fingerprints.add(doc_hash)
                key = digest[:24]
                (loc / (key + ".ids")).write_bytes(raw)
                save(loc / (key + ".refs"), answers)
                plan.append(
                    dict(
                        id=key,
                        kind=kind,
                        bin=BINS[b],
                        cut=len(body),
                        n=len(ids),
                        sha=digest,
                        prefix=doc_hash,
                        refs=sha(loc / (key + ".refs")),
                        limit=8 if kind == "mc" else 32,
                    )
                )
        # Balance length and task without using a single prediction.
        load = [0] * 16
        for row in sorted(plan, key=lambda r: (r["n"], r["id"]), reverse=True):
            rank = load.index(min(load))
            row["rank"] = rank
            load[rank] += row["n"] + 4000
        save(loc / "plan.json", plan)
        audit["splits"][split] = dict(
            n=len(plan),
            categories=dict(Counter(x["kind"] for x in plan)),
            lengths=dict(Counter(x["bin"] for x in plan)),
            cut_min=min(x["cut"] for x in plan),
            max_tokens=max(x["n"] for x in plan),
            sha=sha(loc / "plan.json"),
        )
        print(split, audit["splits"][split])
    assert len(fingerprints) == 1000
    path = HERE / "results/manifest.json"
    if path.exists():
        prior = json.loads(path.read_text())
        assert all(prior[k] == v for k, v in audit.items() if k != "job")
    else:
        save(path, audit)


if __name__ == "__main__":
    prepare()
