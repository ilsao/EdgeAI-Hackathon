"""Predetermine 24 development articles without consulting outcomes."""
import hashlib
import json
import os
from pathlib import Path

here = Path(__file__).resolve().parent
work = Path(os.environ["KV_WORK"])
pool = json.loads((work/"manifest.json").read_text())
lengths = {r["id"]:r["cut"] for p in (work/"highrate_v1/1012881").glob("*.json")
           for r in json.loads(p.read_text())}
tasks = ["passage_retrieval_en","hotpotqa","samsum","multifieldqa_zh","passage_retrieval_zh",
         "qmsum","lcc","musique","2wikimqa","narrativeqa","lsht","repobench-p"]*2
picks=[]
for i,task in enumerate(tasks):
    options=[r for r in pool if r["task"]==task and r["id"] not in picks and
             4096<=lengths[r["id"]]<=r["length"]<=16384]
    pick=min(options,key=lambda r:(abs(lengths[r["id"]]-(5000,10000,14500)[i%3]),
                                   hashlib.sha256(r["id"].encode()).digest()))
    picks.append(pick["id"])
(here/"pilot.json").write_text(json.dumps(picks,indent=2)+"\n")
