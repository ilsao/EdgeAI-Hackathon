"""Freeze five unused articles in each of the twenty B-cohort tasks before selection."""
import hashlib
import json
import random
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from common import WORK, OFFICIAL, tokenizer
from prompt_audit import make_input

ROOT = Path(__file__).resolve().parent
out = WORK / "kvzip_stack"
out.mkdir(exist_ok=True)
previous = [WORK/"manifest.json", *(WORK/"highrate_v1"/f for f in ("holdout.json","confirm-set.json","audit-set.json"))]
prior = [r for p in previous for r in json.loads(p.read_text())]
used = {r["id"] for r in prior}
assert len(used) == 400
quota = Counter(r["task"] for r in json.loads(previous[2].read_text()))
assert set(quota.values()) == {5} and len(quota) == 20
data = {t:[json.loads(line) for line in (WORK/"data"/(t+".jsonl")).open()] for t in sorted({r["task"] for r in prior})}
def digest(s):
    return hashlib.sha256(" ".join(s.split()).encode()).hexdigest()
seen = {digest(r["context"]) for rows in data.values() for r in rows if r["_id"] in used}
tok = tokenizer()
prompts,limits = [json.loads((OFFICIAL/"config"/f).read_text()) for f in ("dataset2prompt.json","dataset2maxlen.json")]
rng = random.Random(3280407)
frozen, rows = [], []
for task in sorted(quota):
    rng.shuffle(data[task])
    n = 0
    for x in data[task]:
        h = digest(x["context"])
        if x["_id"] in used or h in seen: continue
        r = dict(id=x["_id"],task=task,prompt=prompts[task].format(**x),limit=limits[task],answers=x["answers"],classes=x.get("all_classes"))
        ids,cut = make_input(tok,r,x,"original_delayed")
        if not 4096 <= cut <= len(ids) <= 16384: continue
        r["length"] = len(ids)
        rows.append(r)
        frozen.append(dict(id=r["id"],task=task,prefix=cut,length=len(ids),context_sha256=h))
        used.add(r["id"]);seen.add(h);n+=1
        if n==quota[task]: break
    assert n==quota[task],task
rng.shuffle(rows)
(out/"fresh.json").write_text(json.dumps(rows,ensure_ascii=False))
(ROOT/"results"/"fresh-ids.json").write_text(json.dumps(frozen,indent=2))
print("Frozen 100 disjoint IDs and contexts", flush=True)
