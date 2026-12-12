"""Count remaining eligible contexts without printing examples, IDs, task names or scores.

This is an aggregate coverage audit by the evaluator only. It must not save a
future test manifest or look up any labels. Reuse the exact input tokenization.
"""

import json
import sys
from pathlib import Path

here = Path(__file__).resolve().parent
sys.path.insert(0, str(here.parent / "transfer"))
from frozen import WORK, context_hash, delayed, tokenizer

files = [
    "manifest.json",
    "highrate_v1/holdout.json",
    "highrate_v1/confirm-set.json",
    "highrate_v1/audit-set.json",
    "kvzip_stack/fresh.json",
]
prior = [x for name in files for x in json.loads((WORK / name).read_text())]
used = {r["id"] for r in prior}
plans = [
    "transfer/1017138",
    "distill/1017432",
    "latent/1017940",
    "spectral/1018303",
    "blend/1018896",
]
for folder in plans:
    used.update(
        x["id"] for x in json.loads((WORK / folder / "plan.json").read_text())["rows"]
    )
assert len(used) == 2500
tasks = sorted({r["task"] for r in prior})


def rows():
    for task in tasks:
        with (WORK / "data" / (task + ".jsonl")).open() as f:
            for line in f:
                obj = json.loads(line)
                yield task, {k: obj[k] for k in ("context", "input", "_id")}


old = {context_hash(x) for t, x in rows() if x["_id"] in used}
tok = tokenizer()
candidate = set()
groups = set()
for t, x in rows():
    if x["_id"] in used:
        continue
    h = context_hash(x)
    if h in old or h in candidate:
        continue
    ids, cut = delayed(tok, t, x)
    if 4096 <= cut < len(ids) <= 16384:
        candidate.add(h)
        groups.add(t)
result = {
    "prior_ids": len(used),
    "prior_contexts": len(old),
    "remaining_unique": len(candidate),
    "remaining_task_count": len(groups),
}
extended = set()
extended_tasks = set()
all_original = {context_hash(x) for t, x in rows()}
all_ids = {x["_id"] for t, x in rows()}
for extra in sorted((WORK / "data").glob("*_e.jsonl")):
    t = extra.stem[:-2]
    assert t in tasks
    with extra.open() as f:
        for line in f:
            x = json.loads(line)
            if x["_id"] in all_ids:
                continue
            h = context_hash(x)
            if h in all_original or h in extended:
                continue
            ids, cut = delayed(tok, t, x)
            if 4096 <= cut < len(ids) <= 16384:
                extended.add(h)
                extended_tasks.add(t)
result.update(
    original_task_pool=len(tasks),
    extended_new_contexts=len(extended),
    extended_task_count=len(extended_tasks),
)
print(result)
(here / "results/extended_coverage.json").write_text(
    json.dumps(result, indent=2) + "\n"
)
