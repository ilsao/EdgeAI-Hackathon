"""Freeze pilot IDs from task, length and ID only."""
from pathlib import Path
import hashlib
import json
import os

HERE=Path(__file__).resolve().parent
WORK=Path(os.environ["KV_WORK"])/"highrate_v1"
TASKS=["passage_retrieval_en","passage_retrieval_zh","multifieldqa_en","hotpotqa","lcc","samsum",
       "passage_retrieval_en","passage_retrieval_zh","musique","multifieldqa_zh","qmsum","repobench-p"]
sets=[]
for split,file in (("validation","confirm-set.json"),("holdout","audit-set.json")):
    pool=json.loads((WORK/file).read_text())
    seen=set()
    chosen=[]
    for i,task in enumerate(TASKS):
        candidates=[r for r in pool if r["task"]==task and r["id"] not in seen]
        # Cycle short, medium and long articles within each cohort.
        candidates.sort(key=lambda r:(abs(r["length"]-(4800,9600,15000)[i%3]),
                                      hashlib.sha256(("dckv17"+r["id"]).encode()).digest()))
        r=candidates[0]; seen.add(r["id"])
        chosen.append(dict(split=split,task=task,id=r["id"],length=r["length"]))
    sets.append(chosen)
rows=[r for pair in zip(*sets) for r in pair]
assert len({r["id"] for r in rows})==24
path=HERE/"pilot-ids.json"
fresh=json.dumps(rows,indent=2)+"\n"
if path.exists():assert path.read_text()==fresh
else:path.write_text(fresh)
