"""Additional paired, delayed QuALITY and RULER checks, independent of the OJ blind.

One stats worker freezes unlabeled inputs. A later 16-shard external task
runs regress.process and regress.grade in separate processes. A stats task
with source=<run tag> audits the shards and writes the report in that run.
"""

from collections import Counter, defaultdict
import hashlib
import os
from pathlib import Path
import random
import re
import struct
import sys
from unittest.mock import patch

from config import BENCH, DATA, WORK, read, save, sha
from dispatch import POOL
import pooled
from pooled import BF, V13, check
import regress


ROOT = POOL / "results"
SOURCE = Path(__file__).resolve()
SEED = 202612131933
TRAIN = BENCH / "fusion200/training.json"
OLD = {
    "fusion200/training.json": "c5dcceb37a3e16b472657fdd0c406c5d868ca3114ae1f351ba9f365b1db25c96",
    "fresh174/results/plan.json": regress.DIGEST,
    "ruler/results/plan.json": "e9555f057d0efc5c6895b5692a817ebec3fef34aace7c74f6a96d7f188988154",
    "ruler/results/initial/plan.json": "412d4cc48ca3219f5c2350bb5db8d67cbec145a1a517fbcc52e9c04b38cd9dfc",
    "ruler/plan.py": "c7f1a41244160734243e63b58a7f452ad6f7a79795f4905e5a1a9bd230b133bf",
    "ruler/protocol.py": "1e63eea7db0055b295df064c2f3f0c090bf06114ec6c8a3768d301898c1efd5e",
    "oj_proxy/prepare.py": "e8120cc6056f66da7bb44a4653cbc755dfdf158512cbbe5446a268b7665d2ee4",
}
# Fingerprint the two exposed splits only. No blind paths or reference files.
PROXY = {
    "dev": "91d7a06507cbaa50e3376e19d6e6b617f81fb57f04ffd6785e36239f87997ae9",
    "replication": "c8ab8711746474a9ce2ae0c62b784d7fd679b982c3002733c8bcaf61129630f8",
}
RACE = WORK / "response175/race-2fec9fd81f1dc971569a9b729c43f2f0e6436637.parquet"
RACE_HASH = "ea4766ae684939d67e115c0abe7cbe803c198eef77ecfa8557b0d0f32cdbe58d"
COLUMNS = ["article_id", "article", "question_unique_id", "question", "options"]
QUOTA = 14


def digest(buf):
    return hashlib.sha256(buf).hexdigest()


def norm(s):
    return " ".join(s.casefold().split())


def words(s):
    # Same question normalization as the OJ proxy.
    return digest(" ".join(re.findall(r"\w+", s.casefold())).encode())


def body(s):
    # Same article normalization as fresh174 and fusion200.
    return digest(norm(s).encode())


def pack(ids):
    return struct.pack(f"<{len(ids)}I", *ids)


class Exclusions:
    """Document and question registries without storing answers or raw text."""

    def __init__(self, tok, header, end, old):
        import pyarrow as pa
        import pyarrow.json as pj
        import pyarrow.parquet as pq

        self.details = {}
        self.docs, self.questions, self.ids, self.train_ids = set(), set(), set(), set()
        self.prefixes, self.inputs = set(), set()
        self.rows = {(r["bucket"], r["index"]) for r in old["rows"] if r["bucket"]}
        self.seen = {r["doc"]: r for r in old["rows"] if not r["bucket"]}
        self.seen_indices = {r["index"] for r in old["rows"] if not r["bucket"]}
        self.ids.update(r["qid"] for r in old["rows"] if not r["bucket"])
        for key in ("plan.json", "initial/plan.json"):
            prior = read(BENCH / "ruler/results" / key)
            self.rows.update((r["bucket"], r["index"]) for r in prior["rows"])
        check(len(self.rows) == 260 and len(self.seen_indices) == 340, "old row counts")
        self.docs.update(r["body"] for r in old["rows"] if r["bucket"])
        # Read only prompt columns, including for local LongBench JSONL.
        schema = pa.schema([("context", pa.string()), ("input", pa.string())])
        paths = sorted((WORK / "data").glob("*.jsonl"))
        self.details["longbench"] = {p.name: sha(p) for p in paths}
        check(paths, "LongBench source files")
        for path in paths:
            tab = pj.read_json(path, read_options=pj.ReadOptions(block_size=8 << 20, use_threads=False),
                               parse_options=pj.ParseOptions(explicit_schema=schema,
                                                            unexpected_field_behavior="ignore"))
            self.docs.update(body(s) for s in tab["context"].to_pylist())
            self.questions.update(words(s) for s in tab["input"].to_pylist() if s)
        print("external exclusions", "LongBench", len(self.docs), len(self.questions))

        check(sha(RACE) == RACE_HASH, "RACE train")
        race = pq.read_table(RACE, columns=["article", "question"])
        self.docs.update(body(s) for s in set(race["article"].to_pylist()))
        self.questions.update(words(s) for s in race["question"].to_pylist())
        train = read(TRAIN)
        src = WORK / "fusion200/quality-train.parquet"
        check(sha(src) == train["summary"]["source"], "QuALITY train")
        tab = pq.read_table(src, columns=COLUMNS[:-1])
        self.train_ids.update("q" + str(i) for i in tab["article_id"].to_pylist())
        self.ids.update(tab["question_unique_id"].to_pylist())
        self.questions.update(words(s) for s in tab["question"].to_pylist())
        self.docs.update(body(s) for s in set(tab["article"].to_pylist()))
        check(all(r["body"] in self.docs for r in train["rows"]), "training coverage")
        self.details.update(race=RACE_HASH, quality_train=train["summary"]["source"],
                            train_articles=len(self.train_ids))

        for split, expected in PROXY.items():
            root = DATA / split
            check(sha(root / "plan.json") == expected, "proxy", split)
            for r in read(root / "plan.json"):
                blob = (root / (r["id"] + ".ids")).read_bytes()
                cut = r["cut"]
                check(digest(blob) == r["sha"] and digest(blob[:4*cut]) == r["prefix"],
                      "proxy input", split, r["id"])
                self.prefixes.add(r["prefix"])
                self.inputs.add(r["id"])
                ids = struct.unpack(f"<{r['n']}I", blob)
                prefix = tok.decode(ids[:cut], skip_special_tokens=False)
                suffix = tok.decode(ids[cut:], skip_special_tokens=False)
                check(prefix.startswith(header) and suffix.endswith(end), "chat boundary", split)
                text = prefix[len(header):].strip()
                self.docs.add(body(text))
                for section in text.removeprefix("---\n").split("\n\n---\n"):
                    self.docs.add(body(section))
                    self.docs.add(body(section.partition("\n")[2]))
                question = suffix[:-len(end)].strip().partition("\n\n")[2]
                check(question, "proxy suffix", split)
                self.questions.update((words(question), words(question.splitlines()[0])))
        check(len(self.prefixes) == len(self.inputs) == 800, "proxy count")
        print("external exclusions", "proxy", len(self.inputs))
        self.details["proxy"] = PROXY

    def add_ruler(self, tables, split):
        for b, i in sorted(self.rows):
            x = tables[b].slice(i, 1).to_pylist()[0]
            for initial in (True, False):
                try:
                    text, _ = split(x, initial=initial)
                except AssertionError:
                    if initial:
                        raise
                    continue
                self.docs.add(body(text))
            if x["task"].startswith("qa_"):
                self.questions.update(qa_keys(x))
        self.details.update(blocked_docs=len(self.docs), blocked_questions=len(self.questions),
                            old_ruler_rows=len(self.rows), old_quality_rows=len(self.seen_indices))


def qa_keys(x):
    return {words(x["question"]), words(x["question"].split("Question:")[-1])}


def emit(folder, key, doc, task, idx, bucket, prefix, suffix, limit, blocked, **meta):
    check(4096 <= len(prefix) < len(prefix)+len(suffix) <= 16384, "length", key)
    p, s = pack(prefix), pack(suffix)
    check(digest(p) not in blocked.prefixes and digest(p+s)[:24] not in blocked.inputs,
          "proxy overlap", key)
    path = folder / (doc + ".prefix")
    if path.exists():
        check(path.read_bytes() == p, "reused prefix", doc)
    else:
        path.write_bytes(p)
    (folder / (key + ".suffix")).write_bytes(s)
    return dict(id=key, doc=doc, task=task, index=idx, bucket=bucket, cut=len(prefix),
                length=len(prefix)+len(suffix), limit=limit, prefix_sha256=digest(p),
                suffix_sha256=digest(s), **meta)


def quality_rows(folder, source, encode, header, end, blocked, rng):
    """Pack disjoint short validation articles once. Keep same-article controls separate."""
    import pyarrow.parquet as pq

    file = regress.DATA.parent / ("quality-" + source["quality_revision"] + ".parquet")
    check(sha(file) == source["quality_sha256"], "QuALITY validation")
    table = pq.read_table(file, columns=COLUMNS)
    indices = defaultdict(list)
    for idx, aid in enumerate(table["article_id"].to_pylist()):
        indices["q" + str(aid)].append(idx)
    check(len(indices) == 115 and len(blocked.seen) == 85, "QuALITY source count")
    for idx in blocked.seen_indices:
        blocked.questions.add(words(table["question"][idx].as_py()))
    articles, known, available, skipped = {}, [], [], Counter()
    for doc, rows in sorted(indices.items()):
        text = table["article"][rows[0]].as_py().strip()
        h = body(text)
        if doc in blocked.train_ids or h in blocked.docs:
            skipped["article_overlap"] += 1
            continue
        prefix = encode(header + text)
        if doc in blocked.seen:
            old = blocked.seen[doc]
            check(h == old["body"] and digest(pack(prefix)) == old["prefix_sha256"],
                  "same-article control", doc)
            known.append([doc])
        elif len(prefix) < 4096:
            available.append(doc)
        else:
            check(len(prefix) >= 16384, "unexpected eligible fresh article", doc)
            skipped["too_long"] += 1
            continue
        blocked.docs.add(h)
        articles[doc] = (text, h, prefix)

    # Pair a longer and a shorter article to keep lengths comparable. If a
    # pair remains below 4k, use an additional short article. No text is cut.
    available.sort(key=lambda d: (len(articles[d][2]), d))
    def joined(pack_docs):
        return "\n\n".join(f"Passage {j}\n{articles[d][0]}" for j, d in enumerate(pack_docs, 1))
    fresh = []
    while available:
        docs = [available.pop()]
        if available:
            docs.append(available.pop(0))
        while available and len(encode(header + joined(docs))) < 4096:
            docs.append(available.pop(0))
        if len(docs) == 1 or len(encode(header + joined(docs))) < 4096:
            if not fresh:
                skipped["too_short"] += len(docs)
                break
            prior = min(fresh, key=lambda g: len(encode(header + joined(g))))
            if len(encode(header + joined(prior + docs))) <= 15800:
                prior.extend(docs)
            else:
                skipped["too_short"] += len(docs)
        else:
            fresh.append(docs)

    result = []
    for j, docs in enumerate(fresh + known):
        new = len(docs) > 1
        if new:
            rng.shuffle(docs)
            doc = f"pack{j:03d}"
            text = joined(docs)
            prefix = encode(header + text)
            check(body(text) not in blocked.docs, "combined article overlap")
            blocked.docs.add(body(text))
        else:
            doc = docs[0]
            text, _, prefix = articles[doc]
        for pos, aid in enumerate(docs, 1):
            pool = indices[aid]
            rng.shuffle(pool)
            count = 0
            for idx in pool:
                if idx in blocked.seen_indices:
                    continue
                x = table.slice(idx, 1).to_pylist()[0]
                qid = x["question_unique_id"]
                q = x["question"].strip()
                if qid in blocked.ids or words(q) in blocked.questions or norm(q) in norm(text):
                    continue
                check(body(x["article"]) == articles[aid][1], "source article", aid)
                options = "\n".join(f"{l}. {s.strip()}" for l, s in zip("ABCD", x["options"], strict=True))
                focus = f"Passage {pos}" if new else "the passage"
                suffix = encode(f"\n\nBased on {focus}, answer this multiple-choice question. "
                                "Reply with only the letter A, B, C, or D.\n\n" + q + "\n" + options + end)
                if len(prefix) + len(suffix) > 16384:
                    continue
                result.append(emit(folder, "qx-" + str(idx), doc, "quality", idx, 0, prefix,
                                   suffix, 8, blocked, body=body(text), qid=qid,
                                   source_doc=aid, article_body=articles[aid][1],
                                   passage=pos, question=words(q),
                                   cohort="quality_new" if new else "quality_seen"))
                blocked.ids.add(qid)
                blocked.questions.add(words(q))
                count += 1
                if count == (8 if new else 4):
                    break
            if not count:
                skipped["no_question"] += 1
    blocked.details.update(skipped_quality=dict(skipped), validation_articles=len(indices))
    check(any(r["cohort"] == "quality_seen" for r in result), "no same-article controls")
    check(len(fresh) == len({r["doc"] for r in result if r["cohort"] == "quality_new"}),
          "empty fresh pack")
    print("external QuALITY", Counter(r["cohort"] for r in result), len(fresh), skipped)
    return result


def ruler_rows(folder, tables, split, encode, header, end, blocked, rng):
    """Balanced source-bucket rotation, excluding all three earlier RULER panels."""
    pools = defaultdict(lambda: defaultdict(list))
    for b, table in tables.items():
        for idx, name in enumerate(table["task"].to_pylist()):
            if (b, idx) not in blocked.rows:
                pools[name][b].append(idx)
    check(len(pools) == 13, "RULER tasks")
    rows = []
    for task, choices in sorted(pools.items()):
        buckets = sorted(choices)
        rng.shuffle(buckets)
        for b in buckets:
            rng.shuffle(choices[b])
        count = 0
        while count < QUOTA:
            check(any(choices.values()), "not enough eligible RULER rows", task, count)
            for b in buckets:
                while choices[b] and count < QUOTA:
                    idx = choices[b].pop()
                    x = tables[b].slice(idx, 1).to_pylist()[0]
                    check(x["task"] == task and (b, idx) not in blocked.rows, "RULER identity")
                    try:
                        text, request = split(x)
                    except AssertionError:
                        continue
                    keys = qa_keys(x) if task.startswith("qa_") else set()
                    if body(text) in blocked.docs or norm(x["question"]) in norm(text):
                        continue
                    if keys & blocked.questions:
                        continue
                    prefix = encode(header + text)
                    if not 4096 <= len(prefix) < 16384:
                        continue
                    suffix = encode("\n\n" + request + end + x["answer_prefix"])
                    if len(prefix)+len(suffix) > 16384:
                        continue
                    key = f"rx{b}-{idx}"
                    rows.append(emit(folder, key, key, task, idx, b, prefix, suffix,
                                     x["max_new_tokens"], blocked, body=body(text), cohort="ruler",
                                     source_doc=key, question=words(x["question"].split("Question:")[-1])))
                    blocked.docs.add(body(text))
                    blocked.questions.update(keys)
                    count += 1
                    break
        print("external RULER", task, count)
    return rows


def freeze(task, tok):
    import pyarrow.parquet as pq

    folder = ROOT / task["tag"]
    check(not (folder / "plan.json").exists(), "plan already frozen")
    for path, ref in OLD.items():
        check(sha(BENCH / path) == ref, "old file", path)
    # Import the same RULER template splitter and source verifier as fresh174.
    sys.path.insert(0, str(BENCH / "ruler"))
    try:
        import plan
        import protocol
    finally:
        sys.path.pop(0)
    check(Path(plan.__file__).resolve() == BENCH / "ruler/plan.py" and
          Path(protocol.__file__).resolve() == BENCH / "ruler/protocol.py", "RULER modules")
    old = read(BENCH / "fresh174/results/plan.json")
    header, end = tok.apply_chat_template([{"role": "user", "content": "TEXT"}],
        tokenize=False, enable_thinking=False, add_generation_prompt=True).split("TEXT")
    def encode(text):
        return tok.encode(text, add_special_tokens=False)
    rng = random.Random(SEED)
    blocked = Exclusions(tok, header, end, old)
    cols = ["task", "context", "question", "answer_prefix", "max_new_tokens"]
    tables = {b: pq.read_table(protocol.parquet(b), columns=cols) for b in protocol.SOURCE}
    blocked.add_ruler(tables, plan.split)
    rows = quality_rows(folder, old, encode, header, end, blocked, rng)
    rows.extend(ruler_rows(folder, tables, plan.split, encode, header, end, blocked, rng))
    groups = defaultdict(list)
    for r in rows:
        groups[r["doc"]].append(r)
    load = [0.] * 16
    def cost(g):
        return 2 + g[0]["cut"]*.00050 + sum(.12 + r["limit"]*.025 for r in g)
    for g in sorted(groups.values(), key=cost, reverse=True):
        rank = load.index(min(load))
        load[rank] += cost(g)
        for r in g:
            r["shard"] = rank
    info = {k:old[k] for k in ("quality_revision", "quality_sha256", "ruler_revision", "ruler_sha256")}
    counts = {cohort: dict(questions=len(rs), packets=len({r["doc"] for r in rs}),
                            articles=len({r["source_doc"] for r in rs}))
              for cohort in sorted({r["cohort"] for r in rows})
              if (rs := [r for r in rows if r["cohort"] == cohort])}
    manifest = dict(**info, seed=SEED, builder=sha(SOURCE), previous=OLD, exclusions=blocked.details,
                    counts=counts, tasks=dict(Counter(r["task"] for r in rows)), rows=rows)
    verify(manifest)
    save(folder / "plan.json", manifest)
    checksum = sha(folder / "plan.json")
    save(folder / "lock.json", dict(sha256=checksum))
    print("external frozen", checksum, counts, manifest["tasks"])


def verify(manifest):
    check(manifest["previous"] == OLD and manifest["seed"] == SEED, "plan provenance")
    check(all(sha(BENCH / path) == ref for path, ref in OLD.items()), "reference hashes")
    old = read(BENCH / "fresh174/results/plan.json")["rows"]
    seen = {r["doc"]: r for r in old if not r["bucket"]}
    qids = {r["qid"] for r in old if not r["bucket"]}
    train = {r["body"] for r in read(TRAIN)["rows"]}
    rows = manifest["rows"]
    check(len(rows) == len({r["id"] for r in rows}) == len({(r["bucket"], r["index"]) for r in rows}),
          "external IDs")
    prior = {(r["bucket"], r["index"]) for r in old}
    for path in ("plan.json", "initial/plan.json"):
        prior.update((r["bucket"], r["index"]) for r in read(BENCH / "ruler/results" / path)["rows"])
    blocked = {r["body"] for r in old}
    groups, documents = defaultdict(list), {}
    for r in rows:
        check((r["bucket"], r["index"]) not in prior and 4096 <= r["cut"] < r["length"] <= 16384
              and 0 <= r["shard"] < 16 and r["limit"] > 0, "external row", r["id"])
        doc, aid = r["doc"], r["source_doc"]
        groups[doc].append(r)
        check(doc == documents.setdefault(aid, doc), "article re-use", aid)
        if r["bucket"]:
            check(doc == aid == r["id"] and r["cohort"] == "ruler" and r["body"] not in blocked,
                  "RULER", doc)
        else:
            check(r["task"] == "quality" and r["qid"] not in qids and r["article_body"] not in train,
                  "QuALITY", r["id"])
            qids.add(r["qid"])
            if r["cohort"] == "quality_seen":
                check(aid == doc and seen[doc]["prefix_sha256"] == r["prefix_sha256"]
                      and seen[doc]["body"] == r["body"] == r["article_body"], "control", doc)
            else:
                check(r["cohort"] == "quality_new" and aid not in seen and r["article_body"] not in blocked
                      and r["body"] not in blocked and r["passage"] >= 1, "new article", doc)
    tasks = Counter(r["task"] for r in rows if r["bucket"])
    check(len(tasks) == 13 and set(tasks.values()) == {QUOTA}, "RULER coverage")
    check(len(groups) == len({r["prefix_sha256"] for r in rows}) == len({r["body"] for r in rows}),
          "duplicate packets")
    check({r["shard"] for r in rows} == set(range(16)), "external shards")
    for doc, group in groups.items():
        check(len({(r["shard"],r["cut"],r["prefix_sha256"],r["cohort"]) for r in group}) == 1,
              "group", doc)
    return groups


def load_plan(task):
    tag = task["plan"]
    check(re.fullmatch("[a-z0-9_]+", tag), "external plan tag")
    folder = ROOT / tag
    digest = sha(folder / "plan.json")
    check(digest == read(folder / "lock.json")["sha256"] == task.get("plan_sha", digest), "plan hash")
    manifest = read(folder / "plan.json")
    groups = verify(manifest)
    return folder, digest, manifest, groups


def metadata(task, digest):
    # No wrapper-dependent fields. The same identity works through formal.py
    # and the standalone subprocess entry point below.
    check(task["external"] and task["split"] == "external" and V13 in task["names"]
          and not task.get("prompt") and not task.get("regress"), "expected external")
    meta = regress.metadata(task)
    meta["helpers"]["astra/regress.py"] = meta["source"]
    meta["helpers"]["astra/pooled.py"] = sha(Path(pooled.__file__))
    meta.update(split="external", source=sha(SOURCE), plan=digest)
    return meta


def grade(task, groups, manifest, scratch):
    # The reference grader checks the original article IDs. Attribute each
    # answer to its source article during grading, then restore packet IDs.
    # All members of one pack retain the same prefill, bytes and timings.
    by_article = defaultdict(list)
    for doc, group in groups.items():
        for r in group:
            by_article[r["source_doc"]].append(r)
        if group[0]["cohort"] != "quality_new":
            continue
        packet = read(scratch / (doc + ".json"))
        check(packet["doc"] == doc and set(packet["answers"]) == {BF, *task["names"]}, doc)
        check(all(set(a) == {r["id"] for r in group} for a in packet["answers"].values()), doc)
        for aid in sorted({r["source_doc"] for r in group}):
            subset = {name: {r["id"]: a[r["id"]] for r in by_article[aid]}
                      for name, a in packet["answers"].items()}
            save(scratch / (aid + ".json"), dict(packet, answers=subset))
    result = regress.grade(task, by_article, manifest, scratch)
    refs = {r["id"]: r for g in groups.values() for r in g}
    for row in result["rows"]:
        ref = refs[row["id"]]
        check(row["doc"] == ref["source_doc"], "article", row["id"])
        row.update(doc=ref["doc"], cohort=ref["cohort"], source_doc=ref["source_doc"])
    packets = {}
    for packet in result["packets"]:
        ids = packet.pop("questions")
        doc = packet["doc"]
        first = packets.setdefault(doc, dict(packet, questions=[]))
        check(all(first[k] == v for k, v in packet.items()), "repeated packet", doc)
        first["questions"].extend(ids)
    result["packets"] = list(packets.values())
    pooled.check_packets(result, refs, set(task["names"]))
    return result


def run_external(task, phase):
    check(phase in ("encode", "decode", "grade"), "external phase")
    folder, checksum, manifest, groups = load_plan(task)
    meta = metadata(task, checksum)
    rank = task["part"]
    batch = {doc: g for doc, g in groups.items() if g[0]["shard"] == rank}
    scratch = Path(os.environ["SCRATCH_EVAL"]) / task["tag"] / str(rank)
    if phase == "encode":
        save(scratch / "meta.json", meta)
    else:
        check(read(scratch / "meta.json") == meta, "external phases", rank)
    if phase == "grade":
        result = grade(task, batch, manifest, scratch)
        save(ROOT / task["tag"] / f"{rank}.json", dict(**meta, **result))
        print("external grade", task["tag"], rank, len(result["rows"]), len(result["packets"]))
    else:
        # Only redirect token lookup in this isolated subprocess. In particular,
        # the original QuALITY source path must still be used by the grader.
        with patch.object(regress, "DATA", folder):
            regress.process(task, phase, batch, scratch)


def summarize(tag):
    check(re.fullmatch("[a-z0-9_]+", tag), "external source")
    root = ROOT / tag
    spec = read(root / "run.json")
    check(spec["tag"] == tag and spec["parts"] == 16, "job")
    folder, checksum, manifest, groups = load_plan(spec)
    meta = metadata(dict(spec, part=0), checksum)
    meta = {k:v for k,v in meta.items() if k not in ("job", "part", "host")}
    rows, provenance = [], []
    names = spec["names"]
    for rank in range(16):
        path = root / f"{rank}.json"
        shard = read(path)
        check(all(shard[k] == v for k, v in meta.items()) and shard["part"] == rank,
              "shard provenance", rank)
        refs = {r["id"]: r for g in groups.values() for r in g if r["shard"] == rank}
        check(sorted(r["id"] for r in shard["rows"]) == sorted(refs), "shard IDs", rank)
        pooled.check_packets(shard, refs, set(names))
        provenance.append(dict(part=rank, job=shard["job"], host=shard["host"], sha256=sha(path)))
        for r in shard["rows"]:
            ref = refs[r["id"]]
            check(r["cohort"] == ref["cohort"] and r["source_doc"] == ref["source_doc"],
                  "cohort", r["id"])
            item = dict(id=r["id"], doc=ref["doc"], kind=r["kind"], group=ref["cohort"],
                        task=ref["task"], cut=ref["cut"], metric="score", scores={}, cost={})
            pooled.add_result(item, r, ref, False, set(names), {BF, *names})
            check(item["scores"][BF]["agreement"] == 1, "matched", r["id"])
            rows.append(item)
    with patch.object(regress, "DATA", folder):
        for g in groups.values():
            regress.token_bytes(g[0], True)
            for r in g:
                regress.token_bytes(r, False)
    out = dict(**meta, shards=provenance, run_sha256=sha(root / "run.json"),
               selection=manifest["counts"], exclusions=manifest["exclusions"],
               plan_builder=manifest["builder"], sampling_seed=manifest["seed"],
               draws=pooled.DRAWS, seed=pooled.SEED, pooled_sha256=sha(Path(pooled.__file__)))
    sets = {k: [r for r in rows if r["group"] == k] for k in manifest["counts"]}
    fresh = [r for r in rows if r["group"] != "quality_seen"]
    sets.update(all=rows, unseen=fresh,
                unseen_non_niah=[r for r in fresh if not r["task"].startswith("niah_")],
                ruler_non_niah=[r for r in sets["ruler"] if not r["task"].startswith("niah_")])
    for key, members in sets.items():
        out[key] = pooled.subset(members, names)
    out["ruler_tasks"] = {
        task: pooled.subset([r for r in sets["ruler"] if r["task"] == task], names)
        for task in sorted({r["task"] for r in sets["ruler"]})
    }
    save(root / "summary.json", out)
    (root / "report.md").write_text(render(out), encoding="utf-8")
    print("external", tag, {n:(v["performance"], v["ratio"], v["delta_pp"])
                             for n,v in out["unseen"]["candidates"].items()})


def render(out):
    lines = ["# 額外的延後提問配對驗證", "",
             "QuALITY 新文與 RULER 新列合計為主對照。另取既有 QuALITY 文章上的新題，檢查相同文章與提問格式下是否保留效果。"
             "兩組題目分開列出。", "",
             "| 組別 | 題數／封包 | 版本 | 得分／BF16 | Performance %（95% 區間） | 較 v13 百分點（95% 區間） | 滿分保留 | 壓縮率 |",
             "|---|---:|---|---:|---:|---:|---:|---:|"]
    for key, label in (("quality_new", "QuALITY 新文"), ("ruler", "RULER 新列"),
                       ("unseen", "**新文及新列**"), ("ruler_non_niah", "RULER 扣 NIAH"),
                       ("unseen_non_niah", "新文及新列扣 NIAH"), ("quality_seen", "QuALITY 舊文新題")):
        if key not in out:
            continue
        group = out[key]
        for name, c in group["candidates"].items():
            def interval(metric, ci):
                if c[metric] is None or c[ci] is None:
                    return "—"
                lo, hi = c[ci]
                return f"{c[metric]:.2f} [{lo:.2f}, {hi:.2f}]"
            lines.append(f"| {label} | {group['questions']}／{group['packets']} | `{name}` "
                         f"| {c['score']:.3f}／{group['bf16']:.3f} "
                         f"| {interval('performance','performance_ci95')} | {interval('delta_pp','delta_ci95')} "
                         f"| {c['retained']}/{c['correct']} | {c['ratio']:.2f}× |")
    lines += ["", "## H200 的封包成本及單題時間", "",
              "以下只統計新文與新列。", "",
              "| 版本 | 原始 bytes | 封包 bytes | 平均秒 | P95 秒 | 最長秒 | 超過 60 秒 | 峰值 GiB |",
              "|---|---:|---:|---:|---:|---:|---:|---:|"]
    for name, c in out["unseen"]["candidates"].items():
        lines.append(f"| `{name}` | {c['raw']:,} | {c['size']:,} | {c['time_mean']:.2f} "
                     f"| {c['time_p95']:.2f} | {c['time_max']:.2f} | {c['over60']} | {c['peak_gib']:.2f} |")
    new = out["selection"].get("quality_new", {"articles":0, "packets":0})
    old = out["selection"]["quality_seen"]
    lines += [
        "", "## 解讀限制", "",
        f"* QuALITY validation 單篇符合原本長度門檻的 85 篇全已用於回歸。"
        f"本次取 {new['articles']} 篇未使用短文組成 {new['packets']} 個前綴，問題標明文章編號，每篇最多 8 題。"
        "短文組合與原長篇閱讀難度可能不同。"
        f"另有 {old['articles']} 篇原前綴各抽最多 4 個未使用的問題，沿用原模板。兩者都排除原 340 題與校準文章。",
        "* RULER 每任務 14 題，在 4k、8k、16k 來源間輪取。剔除先前 260 個來源列、相同全文與重複的 QA 題幹。"
        "沿用原本的切點，將指令置於還原之後，刪除已解答的範例。重複的題型模板仍存在。",
        "* 比對 OJ 代理開發與複驗的 800 題，檢查題號、前綴、全文、獨立段落與問題。未打開代理 blind 或其參考答案。"
        "無法逐題排除 blind、部分段落及語意重疊。這份額外驗證不能證明官方通過率。",
        f"* 配對重抽 {out['draws']:,} 次，按資料來源及 RULER 任務分層。相同前綴的所有題目一起重抽，每次以總分重算 Performance，"
        "以總位元組重算壓縮率。同一前綴只計一份封包，逐題時間包含完整編解碼成本。未修正多重比較。",
        "* 預測與評分在獨立程序執行，僅評分程序讀取標籤。單題時間不含模型載入與初始化，未在 RTX 5090 驗證。"
        "分片、SHA-256、RULER 任務分組、分數及時間明細見同目錄的 `summary.json`。",
    ]
    return "\n".join(lines) + "\n"


def run(task, model, tok):
    check(task["parts"] == 1 and task["part"] == 0, "external stats worker")
    if task.get("source"):
        return summarize(task["source"])
    return freeze(task, tok)


if __name__ == "__main__":
    run_external(read(Path(sys.argv[1])), sys.argv[2])
