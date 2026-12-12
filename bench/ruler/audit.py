"""Independent cross-check of split boundaries, overlap and aggregate arithmetic."""

import json
import math
import re
import sys
from fractions import Fraction

import pyarrow.parquet as pq
from plan import LEAD
from protocol import HERE, LOCK, SOURCE, STORE, pack, parquet, sha, verify_codec

sys.path.insert(0, str(HERE.parent))
from common import tokenizer


def main():
    plan, job = sys.argv[1:]
    verify_codec()
    results = HERE / "results"
    data = (results / "plan.json").read_bytes()
    assert data == (STORE / plan / "plan.json").read_bytes()
    frozen = json.loads(data)["rows"]
    report = json.loads((results / "summary.json").read_text())
    if report["job"] != job:
        results = STORE / job
        report = json.loads((results / "summary.json").read_text())
    assert report["job"] == job and report["plan_sha256"] == sha(data)
    rows = json.loads((results / "rows.json").read_text())
    assert len(rows) == 128
    for row, source in zip(rows, frozen, strict=True):
        assert source.items() <= row.items()

    fixed = HERE.parent / "fixed"
    assert json.loads((fixed / "results/final.json").read_text())["sha256"] == LOCK
    checks = json.loads((fixed / "cohorts.json").read_text())
    documents = {r["context_sha256"] for r in rows}
    prefixes = {r["prefix_sha256"] for r in rows}
    assert len(documents) == len(prefixes) == 128
    overlaps = {}
    for group in ("dev", "validation"):
        old = (fixed / f"{group}.json").read_bytes()
        assert sha(old) == checks[group]["sha256"]
        other = json.loads(old)
        overlaps[group] = {
            "n": len(other),
            "identical_contexts": len(documents & {r["context_sha256"] for r in other}),
            "identical_prefixes": len(prefixes & {r["prefix_hash"] for r in other}),
        }

    # Only fetch the prompt columns for this check, never labels or predictions.
    tok = tokenizer()
    empty = tok.apply_chat_template(
        [{"role": "user", "content": "{BODY}"}],
        tokenize=False,
        enable_thinking=False,
        add_generation_prompt=True,
    )
    intro = empty.split("{BODY}")[0]
    headers, embedded, qa = 0, 0, []
    for b in SOURCE:
        table = pq.read_table(parquet(b), columns=["context", "task", "question"])
        for r in rows:
            if r["bucket"] != b:
                continue
            x = table.slice(r["index"], 1).to_pylist()[0]
            assert x["task"] == r["task"]
            kind = r["task"].split("_")[0]
            parts = re.split(LEAD[kind], x["context"].strip())
            assert len(parts) == (3 if kind in {"vt", "cwe"} else 2)
            body = parts[-1].strip()
            assert "Question:" not in body and "Answer:" not in body
            h = sha(" ".join(body.split()).encode())
            assert h == r["context_sha256"]
            ids = tok.encode(intro + body, add_special_tokens=False)
            assert len(ids) == r["cut"] and sha(pack(ids)) == r["prefix_sha256"]
            decoded = " ".join(tok.decode(ids).split())
            question = " ".join(x["question"].split())
            headers += bool(re.search(LEAD[kind], body))
            embedded += question in decoded
            if kind == "qa":
                qa.append(sha(question.encode()))
    assert not embedded and not headers
    pooled = report["pooled"]
    tally = {
        k: sum(Fraction(r[k]).limit_denominator() for r in rows)
        for k in ("base", "pred")
    }
    raw = 2 * 36 * 8 * 128 * 2 * sum(r["cut"] for r in rows)
    size = sum(r["size"] for r in rows)
    assert raw == pooled["raw"] and size == pooled["size"]
    assert math.isclose(raw / size, pooled["ratio"])
    assert math.isclose(
        float(100 * tally["pred"] / tally["base"]), pooled["performance"]
    )
    for k, v in tally.items():
        assert math.isclose(float(v), pooled[k])
    # Check whether ceiling scores in the retrieval tasks dominate the total.
    groups = {}
    for label, rest in [
        ("excluding_niah", [r for r in rows if not r["task"].startswith("niah_")]),
        (
            "qa_and_aggregation",
            [r for r in rows if r["task"] in ("qa_1", "qa_2", "cwe", "fwe")],
        ),
    ]:
        base = math.fsum(r["base"] for r in rest)
        pred = math.fsum(r["pred"] for r in rest)
        groups[label] = {
            "n": len(rest),
            "base": base,
            "pred": pred,
            "performance": 100 * pred / base,
        }
    audit = {
        "descriptive_subgroups": groups,
        "job": job,
        "plan_sha256": sha(data),
        "rows_sha256": sha((results / "rows.json").read_bytes()),
        "verified_prefixes": len(prefixes),
        "repeated_task_headers": headers,
        "full_questions_in_prefix": embedded,
        "qa_count": len(qa),
        "qa_unique_questions": len(set(qa)),
        "longbench_overlap": overlaps,
        "score_totals": {k: str(v) for k, v in tally.items()},
        "raw": raw,
        "size": size,
        "performance": float(100 * tally["pred"] / tally["base"]),
        "ratio": raw / size,
    }
    (results / "audit.json").write_text(json.dumps(audit, indent=2) + "\n")
    print(json.dumps(audit))


if __name__ == "__main__":
    main()
