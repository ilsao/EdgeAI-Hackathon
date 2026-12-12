"""Pin the exact two existing cohorts, including their tokenized prompt and suffix digests."""

import hashlib
import json
import struct
import sys
from pathlib import Path

here = Path(__file__).resolve().parent
sys.path.insert(0, str(here.parent / "transfer"))
import frozen as f

sizes = {"dev": 240, "validation": 640}
origins = {"dev": "transfer/1017138", "validation": "blend/1018896"}


def digest(ids):
    return hashlib.sha256(struct.pack(f"<{len(ids)}I", *ids)).hexdigest()


def manifest(name):
    path = here / f"{name}.json"
    lock = json.loads((here / "cohorts.json").read_text())[name]
    assert hashlib.sha256(path.read_bytes()).hexdigest() == lock["sha256"]
    return json.loads(path.read_text())


def fixed_batch(name):
    return [r for r in manifest(name) if r["shard"] == f.shard]


def freeze():
    tok = f.tokenizer()
    stats = {}
    identifiers = set()
    contexts = set()
    for name, origin in origins.items():
        rows = json.loads((f.WORK / origin / "plan.json").read_text())["rows"]
        assert len(rows) == sizes[name]
        texts = f.source(rows, ("context", "input"))
        for r in rows:
            x = texts[r["id"]]
            assert r["id"] not in identifiers and r["context_sha256"] not in contexts
            assert f.context_hash(x) == r["context_sha256"]
            ids, cut = f.delayed(tok, r["task"], x)
            assert 4096 <= cut == r["cut"] < len(ids) == r["length"] <= 16384
            r["prefix_hash"] = digest(ids[:cut])
            r["suffix_hash"] = digest(ids[cut:])
            identifiers.add(r["id"])
            contexts.add(r["context_sha256"])
        blob = (json.dumps(rows, indent=2) + "\n").encode()
        dest = here / f"{name}.json"
        if dest.exists():
            assert dest.read_bytes() == blob
        else:
            dest.write_bytes(blob)
        stats[name] = {
            "n": len(rows),
            "origin": origin,
            "tasks": len({r["task"] for r in rows}),
            "sha256": hashlib.sha256(blob).hexdigest(),
            "prefix": [min(r["cut"] for r in rows), max(r["cut"] for r in rows)],
            "complete": [
                min(r["length"] for r in rows),
                max(r["length"] for r in rows),
            ],
        }
    stats["id_overlap"] = stats["document_overlap"] = 0
    out = here / "cohorts.json"
    if out.exists():
        assert json.loads(out.read_text()) == stats
    else:
        out.write_text(json.dumps(stats, indent=2) + "\n")
    print(json.dumps(stats, indent=2))


def prepare(name):
    f.prepare()
    prefixes = f.torch.load(f.tmp / "prefixes", weights_only=True)
    for i, (r, ids) in enumerate(zip(fixed_batch(name), prefixes, strict=True)):
        assert digest(ids.tolist()) == r["prefix_hash"]
        suffix, limit = f.torch.load(f.tmp / f"suffix{i}", weights_only=True)
        assert digest(suffix.tolist()) == r["suffix_hash"] and r["limit"] == limit


def configure(name):
    assert name in sizes
    f.batch = lambda: fixed_batch(name)
    f.store = f.WORK / "fixed"


if __name__ == "__main__":
    if sys.argv[1] == "freeze":
        freeze()
    else:
        phase, name = sys.argv[1:3]
        configure(name)
        if len(sys.argv) > 3:
            version = sys.argv[3]
            assert version.isascii() and version.replace("_", "").isalnum()
            f.submission = f.ROOT / "highrate/submissions" / version
            lock = json.loads((here.parent / version / "freeze.json").read_text())
            assert set(lock) == {"compress.py", "assets.pt"}
            for k, v in lock.items():
                assert hashlib.sha256((f.submission / k).read_bytes()).hexdigest() == v
        if phase == "prepare":
            prepare(name)
        elif phase == "grade":
            f.grade()
        else:
            assert phase in ("encode", "decode")
            f.compute(phase == "encode")
