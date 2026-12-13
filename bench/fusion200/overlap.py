"""Independent check using each benchmark's *own* normalization convention."""

import json

from narrative import HERE, hash_text, read, sha, source


def audit():
    tab = source()
    rows = read(HERE / "training.json")["rows"]
    plan = read(HERE.parent / "fresh174/results/plan.json")["rows"]
    bodies = {row["body"] for row in plan}
    val_ids = {row["qid"] for row in plan if row["task"] == "quality"}
    ids = {row["doc"] for row in plan if row["task"] == "quality"}
    fixed = {
        row["context_sha256"]
        for subset in ["dev", "validation"]
        for row in read(HERE.parent / "fixed" / (subset + ".json"))
    }
    raw = set()
    normalized = set()
    docs = set()
    qids = set()
    for row in rows:
        for i, *_ in row["queries"]:
            text = tab["article"][i].as_py()
            assert hash_text(text) == row["body"]
            raw.add(sha(" ".join(text.split()).encode()))
            normalized.add(hash_text(text))
            docs.add("q" + str(tab["article_id"][i].as_py()))
            qids.add(tab["question_unique_id"][i].as_py())
    assert len(raw) == len(normalized) == len(docs) == 112 and len(qids) == 1120
    counts = {
        "fixed_context": len(fixed & raw),
        "normalized_context": len(bodies & normalized),
        "article_id": len(docs & ids),
        "qid": len(qids & val_ids),
    }
    print(counts)
    assert max(counts.values()) == 0
    (HERE / "results/overlap.json").write_text(json.dumps(counts, indent=2) + "\n")


if __name__ == "__main__":
    audit()
