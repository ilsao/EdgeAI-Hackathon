"""Submit the frozen validation to a resident Slurm pool from the control host.

This utility only queues descriptors. It never imports torch or a compressor.
For the cluster setup see jobs.md. An independent rerun needs a fresh ASTRA_POOL.
"""
import argparse
import json
from pathlib import Path
import platform
import subprocess
import time

from dispatch import POOL,submit
from check_delivery import validate

HERE=Path(__file__).resolve().parent
PLAN="058ac02ae9ac1fbc6431936c2fd8517b36df6dd00fcc512683efac644e41d553"
CASES=[[4096,"delayed",32],[4097,"short",16],[8193,"constant",16],
       [16384,"random",32],[16384,"short",32],[16384,"delayed",512],[16384,"prompt",512]]

def work(locks,stages):
    jobs={}
    names=list(locks)
    def add(tag,kind="formal",p=50,parts=16,ranks="0-15",requires=(),**fields):
        assert tag not in jobs
        if tag!="extplan":
            fields["release"]=locks
        jobs[tag]=(requires,dict(tag=tag,kind=kind,parts=parts,which=ranks,priority=p,**fields))
    def stats(tag,op,requires=(),rank=0,**fields):
        add(tag,"stats",1,1,str(rank),requires,op=op,**fields)
    if "check" in stages:
        stats("verifyfiles","rebuild",delivery=True,rank=6)
        codecs=[n for n in names if n!="v13_r180"]
        add("verifytime","stress",10,len(codecs),names=codecs,locks=locks,
            check_remap=True,cases=CASES)
    if "pair" in stages:
        add("verifyreg",p=20,split="regress",regress=True,names=names)
        add("verifylb",p=21,split="lb",full=True,names=names)
        stats("accept","pooled",["verifylb","verifyreg"],3,lb=["verifylb"],reg=["verifyreg"],names=names)
    if "external" in stages:
        if not (POOL/"results/extplan/lock.json").exists():
            stats("extplan","external",rank=4)
        add("extval","train",30,external=True,split="external",plan="extplan",plan_sha=PLAN,
            names=names,requires=["extplan"])
        stats("extreport","external",["extval"],12,source="extval")
    if "blind" in stages:
        add("unseen",p=31,split="blind",names=names)
        add("blindrep","summary",1,1,"11",["unseen"],runs=["unseen"],formal=True)
    if "replication" in stages:
        add("auditrep",p=32,split="replication",names=names)
        add("repaudit","summary",1,1,"13",["auditrep"],runs=["auditrep"],formal=True)
        add("repfull",p=33,split="replication",prompt=True,names=names)
        stats("repfullrep","prompt",["repfull"],15,source="repfull")
    if "prompt" in stages:
        add("certfull",p=34,split="lb",prompt=True,names=names)
        stats("certfullrep","prompt",["certfull"],14,source="certfull")
    if "legacy" in stages:
        add("legacy1","train",35,legacy=True,names=names,files=locks)
        stats("legacyreport","legacy",["legacy1"],5,source="legacy1")
    if "batch30" in stages:
        add("batch30","train",10,8,"0-7",batch30=True)
    if "supplement" in stages:
        add("keelguard","stats",40,8,"0-7",op="keel_margin")
        stats("anchor","anchor",["accept","repfullrep","repaudit","certfullrep"],7)
    if "overview" in stages:
        stats("overview","overview",["accept","extreport","legacyreport","blindrep","repaudit",
                                       "certfullrep","repfullrep"],5)
    if "handoff" in stages:
        pair=["v13_r180","asp_zephyr","asp_keel"]
        add("handoff","stats",41,32,op="handoff",split="lb",short_only=False,
            names=pair,locks={n:locks[n] for n in pair},
            source_sha="92408ef9079f1bffaf84aba306b6ea08936ce8e81995710ec8b57df7818b511e")
    if "repseed" in stages:
        pair=["v13_r180","asp_zephyr","asp_keel"]
        add("repseed","stats",42,48,op="handoff",split="replication",short_only=False,
            names=pair,locks={n:locks[n] for n in pair},
            source_sha="92408ef9079f1bffaf84aba306b6ea08936ce8e81995710ec8b57df7818b511e")
    if "compatibility" in stages:
        stats("compatibility","compatibility",["handoff","repseed","certfullrep","repfullrep"],3)
    if "panels" in stages:
        stats("panels","panels",["accept","certfullrep","repfullrep","repaudit"],7,
              names=names,delayed="auditrep",prompt="repfull",dashboard=["accept","certfull"])
    return jobs

def verify_host():
    print(platform.node(),POOL,flush=True)
    # The local Slurm partition file is available even when the controller
    # is overloaded. Each running sbatch worker independently asserts its
    # SLURM_JOB_PARTITION. No work runs on the host invoking replay.py.
    conf=Path("/etc/slurm/slurm.conf")
    if not (conf.is_file() and any(line.startswith("PartitionName=h200_256gpu ")
                                    for line in conf.read_text().splitlines())):
        lines=subprocess.check_output(["sinfo","-a","-h","-o","%P"],text=True,timeout=30).splitlines()
        if "h200_256gpu" not in lines:
            raise RuntimeError("Expected the h200_256gpu Slurm partition")
    if (POOL/"STOP").exists():
        raise RuntimeError("Stopped pool")
    if not (POOL/"results").is_dir():
        raise RuntimeError("Start a resident Slurm pool before dispatch")

def finished(tag,locks):
    spec=POOL/"results"/tag/"run.json"
    if not spec.exists():return False
    record=json.loads(spec.read_text())
    parts=record["parts"]
    if "release" in record and record["release"]!=locks:
        raise RuntimeError("Mismatched release for "+tag)
    if any((POOL/"fail").glob("*-"+tag+"-*.json")):
        raise RuntimeError("Failed shard for "+tag)
    done=list((POOL/"done").glob("*-"+tag+"-*.json"))
    if len(done)<parts:
        return False
    if sorted(json.loads(path.read_bytes())["part"] for path in done)!=list(range(parts)):
        raise RuntimeError("Missing or repeated shard for "+tag)
    if record["kind"] in ("train","formal"):
        for part in range(parts):
            shard=json.loads((spec.parent/f"{part}.json").read_bytes())
            if shard.get("part")!=part or shard.get("files")!=locks:
                raise RuntimeError(f"Unexpected codec in {tag} shard {part}")
    if tag in ("handoff","repseed"):
        n,limit=(156,512) if tag=="handoff" else (600,32)
        report=json.loads((spec.parent/"summary.json").read_text())
        if report["n"]!=n or report["meta"]["files"]!=record["locks"] or report["meta"]["windows"]!=[limit]:
            raise ValueError("Invalid handoff summary")
    if record["kind"]=="stress":
        from time_audit import timing
        result=timing([spec.parent],locks,CASES)
        print("Measured GPU timing only",result,flush=True)
        if any(x["over60"] or x["thirty_at_slowest"]>1800 for x in result.values()):
            raise RuntimeError("Local timing budget exceeded for "+tag)
    return True

def descriptor(job):
    expected=dict(job)
    expected["ranks"]=[]
    for span in expected.pop("which").split(","):
        bounds=list(map(int,span.split("-")))
        expected["ranks"].extend(range(bounds[0],bounds[-1]+1))
    return expected

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stages",nargs="+",choices=["check","pair","external","blind","replication","prompt","legacy","panels","handoff","repseed","overview","compatibility","supplement","batch30"])
    parser.add_argument("--show",action="store_true")
    parser.add_argument("--resume",action="store_true",help="Reuse existing, identical task descriptors.")
    parser.add_argument("--timeout",type=int,default=14400,help="Maximum time to monitor in seconds.")
    args=parser.parse_args()
    deadline=time.monotonic()+args.timeout
    locks=json.loads((HERE/"blind-lock.json").read_text())
    validate(locks,HERE.parents[1]/"highrate/submissions")
    jobs=work(locks,args.stages)
    if args.show:
        print(json.dumps(jobs,indent=2))
        return
    verify_host()
    pending=set(jobs)
    submitted=set()
    while pending:
        if time.monotonic()>deadline or (POOL/"STOP").exists():
            raise RuntimeError("Monitoring stopped with pending tasks "+str(sorted(pending)))
        ready=[]
        for tag,(dependencies,job) in jobs.items():
            if tag not in pending: continue
            file=POOL/"results"/tag/"run.json"
            if tag in submitted:
                if finished(tag,locks):
                    print("Completed",tag,flush=True)
                    pending.remove(tag)
                continue
            if file.exists():
                old=json.loads(file.read_text())
                if not args.resume or old!=descriptor(job):
                    raise RuntimeError("Unexpected existing tag "+tag)
                submitted.add(tag)
            elif all(finished(x,locks) for x in dependencies):
                ready.append(job)
            elif any(x not in jobs and not (POOL/"results"/x/"run.json").exists() for x in dependencies):
                raise RuntimeError("Missing prerequisite for "+tag)
        if ready:
            verify_host()
            for job in ready:
                submit(**job)
                submitted.add(job["tag"])
        if pending:time.sleep(8)

if __name__=="__main__":
    main()
