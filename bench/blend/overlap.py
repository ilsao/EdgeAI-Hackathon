"""Content-defined fingerprints for a metadata-only LongBench-E overlap audit.

Sample the starts of 256-byte strings using a rolling checksum of adjacent byte pairs.
A sample shared by two different contexts must also match a 128-bit BLAKE2b digest.
No text, ID, fingerprint or task-level count leaves the evaluation job.
"""

import hashlib
import json
import sys
from pathlib import Path

import numpy as np

here = Path(__file__).resolve().parent
sys.path.insert(0, str(here.parent / "transfer"))
from frozen import WORK, context_hash, delayed, tokenizer

seeds = np.random.default_rng(4285041).integers(0, 2**32, 65536, dtype=np.uint32)


def signatures(context):
    text = " ".join(context.casefold().split()).encode()
    u = np.frombuffer(text, dtype=np.uint8).astype(np.uint16)
    if len(u) < 256:
        return {hashlib.blake2b(text, digest_size=16).digest()}
    code = seeds[(u[:-1] << 8) + u[1:]]
    running = np.empty(len(u), dtype=np.uint32)
    running[0] = 0
    np.cumsum(code, out=running[1:], dtype=np.uint32)
    checksum = running[255:] - running[:-255]
    starts = np.flatnonzero((checksum & 63) == 0)
    chunks = {
        hashlib.blake2b(text[i : i + 256], digest_size=16).digest()
        for i in starts.tolist()
    }
    if not chunks:
        chunks.add(hashlib.blake2b(text[:256], digest_size=16).digest())
    return chunks


def source(files):
    for path in files:
        with path.open() as f:
            for line in f:
                obj = json.loads(line)
                yield (
                    path.stem.removesuffix("_e"),
                    {k: obj[k] for k in ("_id", "context", "input")},
                )


def index():
    raw = sorted(
        p for p in (WORK / "data").glob("*.jsonl") if not p.stem.endswith("_e")
    )
    assert len(raw) == 21
    ids, docs, sigs = set(), set(), set()
    for t, x in source(raw):
        ids.add(x["_id"])
        h = context_hash(x)
        if h not in docs:
            docs.add(h)
            sigs.update(signatures(x["context"]))
    return ids, docs, sigs


def run():
    ids, docs, sigs = index()
    tok = tokenizer()
    files = sorted((WORK / "data").glob("*_e.jsonl"))
    n = 0
    disjoint = 0
    low = 0
    independent = 0
    keep = set()
    groups = set()
    for task, x in source(files):
        h = context_hash(x)
        if x["_id"] in ids or h in docs:
            continue
        tokens, cut = delayed(tok, task, x)
        if not 4096 <= cut < len(tokens) <= 16384:
            continue
        docs.add(h)
        n += 1
        features = signatures(x["context"])
        shared = len(features & sigs)
        disjoint += int(shared == 0)
        if shared > 0.10 * len(features):
            continue
        low += 1
        if len((features & sigs) | (features & keep)) > 0.10 * len(features):
            continue
        independent += 1
        groups.add(task)
        keep.update(features)
    result = {
        "distinct_full_texts": n,
        "no_matching_samples": disjoint,
        "at_most_ten_percent_original": low,
        "at_most_ten_percent_including_previous_extended": independent,
        "task_count": len(groups),
    }
    print(result)
    (here / "results/overlap.json").write_text(json.dumps(result, indent=2) + "\n")


if __name__ == "__main__":
    run()
