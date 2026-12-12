"""Resume independent, already-frozen evaluations. Preserve successful shards and record every job."""
import fcntl
import getpass
import json
import os
import re
import subprocess
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
RESULTS = HERE/"results"
DATA = Path(os.getenv("KV_WORK",f"/work/{getpass.getuser()}/edgeai-kv"))/"kvzip_stack"
JOBS = RESULTS/"jobs.json"
RECORD = RESULTS/"executions.json"
STAGES = ("stress","distortion","fresh","A","B","C")
SINGLES = {"stress","distortion"}


def write(path,data):
    tmp=path.with_suffix(".tmp")
    tmp.write_text(json.dumps(data,indent=2)+"\n")
    tmp.replace(path)


def query(*args):
    return subprocess.check_output(list(args),cwd=ROOT,text=True).strip()


def queue():
    rows=query("squeue","-a","-r","-h","-u",getpass.getuser(),"-o","%F|%K|%T|%P").splitlines()
    return [(p[0],p[1]) for line in rows if (p:=line.strip().split("|"))[3]=="h200_256gpu"]


def completed(stage,shard,jobs):
    if stage=="distortion":
        p=RESULTS/"distortion.json"
        return p.exists() and json.loads(p.read_text())["job"]==jobs[stage]
    return (DATA/jobs[stage]/f"{shard}.json").exists()


def submit(stage,shards,jobs,excluded):
    node_args=",".join(f"25a-hgpn{i}" for i in sorted(excluded))
    args=["sbatch","--parsable","--mem=96G",f"--exclude={node_args}"]
    if stage in SINGLES:
        args+=["--time=00:15:00","bench/job.sbatch","kvstack-"+stage]
        if stage=="stress":
            args.append("stress")
    else:
        args += ["--time=00:40:00","--array="+",".join(map(str,shards)),
                 "--export=ALL,KVSTACK_RESULT_JOB="+jobs[stage],"bench/job.sbatch","kvstack-eval",stage]
    job=query(*args).split(";")[0]
    assert job.isdigit()
    if stage in SINGLES:
        jobs[stage]=job
        write(JOBS,jobs)
    print("submitted",stage,shards,job,flush=True)
    return job


def terminal(entry,shard,stage):
    job=entry["job"]
    label=job if stage in SINGLES else f"{job}_{shard}"
    rows=query("sacct","-X","-n","-P","-j",label,"-o","JobID%35,State%35,NodeList%60").splitlines()
    for line in rows:
        task,state,node=line.split("|")[:3]
        if task.strip()!=label:
            continue
        state=state.strip().split()[0]
        if state in {"RUNNING","COMPLETING","CONFIGURING","PENDING"}:
            return None
        if state=="COMPLETED":
            raise RuntimeError(f"{label} completed without output for {stage}")
        if state in {"FAILED","OUT_OF_MEMORY","TIMEOUT","NODE_FAIL","CANCELLED","PREEMPTED","BOOT_FAIL"}:
            return state,node.strip()
    return None


def main():
    record=json.loads(RECORD.read_text()) if RECORD.exists() else {"runs":[],"excluded":["006","008","124","149"],"failures":{}}
    while True:
        jobs=json.loads(JOBS.read_text())
        live=queue()
        # Includes pending requests and all other jobs of this user in the H200 partition.
        slots=max(0,16-len(live))
        owners={p[0] for p in live}
        waiting=0
        for stage in STAGES:
            todo=[]
            for shard in ([0] if stage in SINGLES else range(16)):
                if completed(stage,shard,jobs):
                    continue
                waiting+=1
                previous=[e for e in record["runs"] if e["stage"]==stage and shard in e["shards"]]
                if previous:
                    latest=previous[-1]
                    if (latest["job"],str(shard)) in live or (stage in SINGLES and latest["job"] in owners):
                        continue
                    status=terminal(latest,shard,stage)
                    if not status:
                        continue
                    key=f"{latest['job']}_{shard}"
                    if key not in record["failures"]:
                        state,node=status
                        log=ROOT/"logs/slurm"/f"slurm-{latest['job']}_{'4294967294' if stage in SINGLES else shard}.out"
                        tail=log.read_text(errors="replace")[-14000:] if log.exists() else ""
                        if state=="FAILED" and not any(s in tail for s in ("CUDA out of memory","No space left","Input/output error","Bus error","Stale file handle")):
                            raise RuntimeError(f"Check unexpected failure in {log}")
                        record["failures"][key]=dict(stage=stage,state=state,node=node,log=str(log.relative_to(ROOT)))
                        if re.fullmatch("25a-hgpn[0-9]+",node):
                            record["excluded"]=sorted(set(record["excluded"])|{node.split("hgpn")[-1]})
                        write(RECORD,record)
                    if len(previous)>=4:
                        raise RuntimeError(f"Inspect recurrent failure {stage}/{shard}")
                todo.append(shard)
            if slots and todo:
                dispatch=todo[:slots]
                job=submit(stage,dispatch,jobs,record["excluded"])
                record["runs"].append(dict(stage=stage,shards=dispatch,job=job))
                write(RECORD,record)
                slots-=len(dispatch)
        if not waiting:
            print("All frozen evaluations complete",flush=True)
            break
        time.sleep(30)


if __name__=="__main__":
    # Prevent two dispatchers from assigning the same shard.
    with (DATA/".dispatcher.lock").open("a") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        main()
