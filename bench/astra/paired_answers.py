"""Check full decoded-text agreement before the original workers release scratch.

Only the original 624 regression cases are allowed. Never pass the scratch KV,
prompts or model responses back to the controller. Hashes of predictions are
temporary worker-side join keys. The retained summary contains counts only.
"""
from hashlib import sha256
import os
from pathlib import Path
from config import read,save,sha
from dispatch import POOL

ROOT=POOL/"results"
BF="matched"
BASE="v13_r180"

def local(task,audit):
    scratch=Path(os.environ["SCRATCH_EVAL"])
    job=os.environ["SLURM_JOB_ID"]
    rank=int(os.environ["SLURM_ARRAY_TASK_ID"])
    assert task["part"]==rank
    digests={}
    for split,entries in audit["meta"].items():
        assert split in ("lb","reg")
        for entry in entries:
            tag=entry["tag"]
            if set(entry["files"]).isdisjoint(audit["files"]):
                continue
            for item in entry["shards"]:
                if item["job"]!=job:continue
                part=item["part"]
                path=ROOT/tag/f"{part}.json"
                assert sha(path)==item["sha256"]
                shard=read(path)
                folder=scratch/tag
                if split=="reg":folder=folder/str(part)
                meta=read(folder/"meta.json")
                assert meta["job"]==job and meta["part"]==part and meta["files"]==shard["files"]
                for r in shard["rows"]:
                    key=r["id"]
                    if split=="lb":
                        stored=read(folder/(key+".json"))
                        assert stored["cost"]==r["cost"]
                        texts=stored["texts"]
                    else:
                        stored=read(folder/(r["doc"]+".json"))
                        texts={k:v[key]["text"] for k,v in stored["answers"].items()}
                        for n,c in stored["cost"].items():
                            assert c["sha256"]==r["cost"][n]["sha256"]
                            assert stored["answers"][n][key]["decode"]==r["cost"][n]["decode"]
                    assert texts.keys()==r["scores"].keys()
                    for n,text in texts.items():
                        if n!=BF and n not in audit["files"]:continue
                        if "agreement" in r["scores"][n]:
                            assert int(text==texts[BF])==r["scores"][n]["agreement"]
                        group="lb" if split=="lb" else r["kind"]
                        value=sha256((key+"\0"+text).encode()).hexdigest()
                        row=digests.setdefault(group,{}).setdefault(key,{})
                        assert row.setdefault(n,value)==value
    save(ROOT/task["tag"]/f"{rank}.json",dict(job=job,digests=digests))

def merge(task,audit):
    allrows={}
    names=list(audit["files"])
    for i in range(16):
        part=read(ROOT/task["source"]/f"{i}.json")
        for group,rows in part["digests"].items():
            for key,results in rows.items():
                row=allrows.setdefault(group,{}).setdefault(key,{})
                for n,value in results.items():
                    assert row.setdefault(n,value)==value
    assert {k:len(v) for k,v in allrows.items()}=={"lb":156,"quality":340,"ruler":128}
    total=[r for rows in allrows.values() for r in rows.values()]
    assert all(set(r)=={BF,*names} for r in total)
    def counts(rows,g):
        out={}
        for n in names:
            bf=sum(r[n]==r[BF] for r in rows)
            previous=audit[g]["candidates"][n]["agreement"]
            if previous is not None:
                assert abs(bf/len(rows)-previous)<1e-8
            out[n]=dict(bf16=bf,v13=sum(r[n]==r[BASE] for r in rows),
                        gained=sum(r[n]==r[BF]!=r[BASE] for r in rows),
                        lost=sum(r[BASE]==r[BF]!=r[n] for r in rows))
        return dict(n=len(rows),candidates=out)
    result=dict(files=audit["files"],accept=sha(ROOT/"accept/summary.json"),
                source=sha(Path(__file__)),all=counts(total,"all"))
    for g,rows in allrows.items():
        result[g]=counts(list(rows.values()),g)
    save(ROOT/task["tag"]/"summary.json",result)
    print(result["all"])

def run(task,model,tok):
    audit=read(ROOT/"accept/summary.json")
    assert audit["all"]["questions"]==624 and audit["mode"]=="delayed"
    assert audit["files"]==read(Path(__file__).with_name("blind-lock.json"))
    (merge if "source" in task else local)(task,audit)
