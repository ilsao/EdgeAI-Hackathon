"""Archive aggregate metrics and a reproducible run ledger, excluding prompts and answers."""
from pathlib import Path
from datetime import datetime,timezone,timedelta
from dispatch import POOL
from config import read,save,sha,FILES

HERE=Path(__file__).resolve().parent
TIMEZONE=timezone(timedelta(hours=8))
def stamp(seconds):
    return datetime.fromtimestamp(seconds,TIMEZONE).isoformat(timespec="seconds")
def run(task,model,tok):
    root=POOL/"results"
    target=root/task["tag"]
    evidence=target/"evidence"
    evidence.mkdir(exist_ok=True)
    master={}
    for tag in task["tags"]:
        d=root/tag
        spec=read(d/"run.json")
        assert spec["tag"]==tag
        artifacts=[]
        for pattern in ("run.json","lock.json","summary.json","report.md","regression.json","*-stress.json","source.json","index.html","comparison.csv"):
            for path in d.glob(pattern):
                if path.name.endswith(".json") and path.name!="run.json":
                    read(path)
                copy=evidence/tag/path.name
                copy.parent.mkdir(exist_ok=True)
                copy.write_bytes(path.read_bytes())
                assert sha(copy)==sha(path)
                artifacts.append([path.name,sha(copy)])
        if spec["kind"] in ("formal","stress","train") or tag in ("handoff","repseed","keelguard"):
            for path in sorted(d.glob("[0-9]*.json")):
                if path.stem.isdigit():
                    artifacts.append([path.name,sha(path)])
        if spec.get("op")=="wire_check":
            for path in sorted(d.glob("[0-9]*.json")):
                (evidence/tag/path.name).write_bytes(path.read_bytes())
                artifacts.append([path.name,sha(path)])
        master[tag]=dict(kind=spec["kind"],artifacts=artifacts)
    jobs={}
    for path in sorted((POOL/"done").glob("*.json")):
        if not path.is_file():continue
        row=read(path)
        by_tag=jobs.setdefault(row["tag"],dict(kind=row["kind"],parts=row["parts"],shards=[]))
        if not all(k in row for k in ("rank","start","elapsed","job","part")):continue
        by_tag["shards"].append([row["part"],row["rank"],row["job"],stamp(row["start"]),round(row["elapsed"],2)])
    failures={}
    for path in sorted((POOL/"fail").glob("*.json")):
        row=read(path)
        failures.setdefault(row["tag"],[]).append(row["part"])
    retries={}
    for path in sorted(root.glob("*/again-*.json.log")):
        row=read(path)
        retries.setdefault(row["tag"],[]).append([row["part"],row["rank"],row["job"],stamp(row["start"])])
    save(evidence/"ledger.json",dict(
        pool=str(POOL),snapshot=stamp(datetime.now(TIMEZONE).timestamp()),shard_columns=["part","rank","slurm_job","start","seconds"],
        successful_tasks=jobs,failed_tasks_remaining=failures,retried=retries))
    codecs={}
    for name in task["names"]:
        folder=FILES/name
        assert {p.name for p in folder.iterdir()}=={"compress.py","assets.pt"}
        files={}
        for f,maxsize in [("compress.py",2**20),("assets.pt",100*2**20)]:
            size=(folder/f).stat().st_size
            assert 0<size<=maxsize
            files[f]=dict(bytes=size,sha256=sha(folder/f))
        codecs[name]=files
    lock=HERE/"blind-lock.json"
    scripts={str(path.relative_to(HERE)):sha(path) for path in sorted(HERE.rglob("*"))
             if path.is_file() and "results" not in path.parts and path.suffix in (".py",".inc",".sbatch")}
    for label in ("recipes.json","decision.md"):
        scripts[label]=sha(HERE/label)
    save(evidence/"index.json",dict(ledger=sha(evidence/"ledger.json"),submissions=codecs,results=master,
                                    release_lock=dict(sha256=sha(lock),time=stamp(lock.stat().st_mtime)),
                                    scripts=scripts))
    if task.get("check"):
        from verify_archive import audit
        checked=audit(evidence,root,partial=task.get("partial",False))
        print("verified",checked)
        save(target/"summary.json",checked)
    print("aggregate-only archive",evidence,len(master),len(jobs))
