"""Prepare a nonoverlapping English LongBench screening pool."""
import hashlib
import json
import random
import struct
from config import DATA,WORK,BENCH,read,save,sha
from dispatch import POOL
from lbplan import LBF_MAXLEN, LB_PROMPTS, MANIFEST

def run(task,model,tok):
    root=POOL/"results"/task["tag"]
    seed="heldout-context-13-12"
    prior=[r for name in ("dev","validation") for r in read(BENCH/f"fixed/{name}.json")]
    used={r["context_sha256"] for r in prior}
    blocked={r["id"] for r in prior}|{r["id"] for r in read(MANIFEST)["rows"]}
    raw={task:WORK/"data"/(task+".jsonl") for task in LBF_MAXLEN}
    for path in raw.values():
        for line in path.open():
            row=json.loads(line)
            if row["_id"] in blocked:
                used.add(hashlib.sha256(row["context"].encode()).hexdigest())
    rows=[]
    for name,path in raw.items():
        source=[json.loads(line) for line in path.open()]
        random.Random(seed+name).shuffle(source)
        cnt=0
        for row in source:
            key=row["_id"]
            sig=hashlib.sha256(row["context"].encode()).hexdigest()
            if sig in used or key in blocked:
                continue
            tmpl=LB_PROMPTS[name][0]
            prompt=tmpl.format(context=row["context"],input=row["input"])
            tail=tmpl.split("{context}")[1].format(input=row["input"])
            if len(prompt)>96000:
                continue
            chat=tok.apply_chat_template([dict(role="user",content=prompt)],add_generation_prompt=True,tokenize=False,enable_thinking=False)
            enc=tok(chat,add_special_tokens=False,return_offsets_mapping=True)
            ids=enc["input_ids"]
            if not 4096<=len(ids)<=16000:
                continue
            boundary=chat.index(prompt)+len(prompt)-len(tail)
            n=next(i for i,(a,b) in enumerate(enc["offset_mapping"]) if a>=boundary)
            if not 4096<=n<len(ids):continue
            used.add(sig)
            blocked.add(key)
            payload=struct.pack(f"<{len(ids)}I",*ids)
            (root/(key+".ids")).write_bytes(payload)
            pathref=root/(key+".refs")
            save(pathref,dict(answers=row["answers"],classes=row.get("all_classes")))
            rows.append(dict(id=key,task=name,n=len(ids),limit=LBF_MAXLEN[name],cut=n,context_sha256=sig,sha=hashlib.sha256(payload).hexdigest(),prefix=hashlib.sha256(payload[:4*n]).hexdigest(),refs=sha(pathref)))
            cnt+=1
            if cnt>=task.get("limit",18):break
        print("plan",name,cnt)
    cost=[0]*16
    for r in sorted(rows,key=lambda r:r["n"]-r["cut"]+r["limit"]+r["n"]/125,reverse=True):
        i=cost.index(min(cost))
        cost[i]+=r["n"]-r["cut"]+r["limit"]+r["n"]/125
        r["rank"]=i
    save(root/"plan.json",rows)
    print("prepared",len(rows),sha(root/"plan.json"))
