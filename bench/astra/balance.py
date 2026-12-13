"""Reassign unopened formal shards to existing workers. No inference or new jobs."""
from pathlib import Path
import argparse,json,time,os
from dispatch import POOL

def read(p):
    return json.loads(p.read_bytes())

def durations(tag):
    return {o["part"]:o["elapsed"] for p in (POOL/"done").glob("*-"+tag+"-*.json") for o in (read(p),)}

def plan(costs,move):
    stamp=time.time()
    reserved=[0.]*16
    for p in (POOL/"active").glob("*.json"):
        try:
            task=read(p)
        except FileNotFoundError:
            continue
        rank=task["ranks"][0]
        beat=read(POOL/"beats"/f"{rank}.json")
        past=stamp-beat["time"] if beat["name"]==p.stem else 0.
        expected=costs.get(task["tag"],{}).get(task["part"],80.)
        reserved[rank]+=max(10,expected-past)
    staged={}
    for p in sorted((POOL/"queued").glob("*.json")):
        try:
            task=read(p)
        except FileNotFoundError:
            continue
        tag,part=task["tag"],task["part"]
        assert len(task["ranks"])==1
        r=task["ranks"][0]
        t=costs.get(tag,{}).get(part,60.)
        if tag in move:
            assert task["kind"]=="formal"
            staged.setdefault(tag,[]).append((p,r,t,task))
        else:
            reserved[r]+=t
    records=[]
    before=reserved.copy()
    for tag,items in staged.items():
        # Never delay an early stage purely to make a later stage finish sooner.
        # Starting from its original schedule, improve the within-stage workload.
        assignment={}
        for p,r,t,o in items:
            before[r]+=t
            reserved[r]+=t
            assignment[p]=r
        while True:
            best=None
            new=min(range(16),key=reserved.__getitem__)
            for p,r,t,o in items:
                old=assignment[p]
                saved=reserved[old]-reserved[new]-t
                if saved>20 and (best is None or saved>best[0]):
                    best=(saved,p,t,old)
            if not best:break
            _,p,t,old=best
            assignment[p]=new
            reserved[old]-=t
            reserved[new]+=t
        for p,r,t,o in items:
            new=assignment[p]
            if r!=new:
                records.append((p,o,r,new))
    print("before",list(map(round,before)),"after",list(map(round,reserved)))
    for p,o,r,new in records:print(o["tag"],o["part"],r,"->",new)
    return records

def apply(records):
    control=POOL/"assignments"
    control.mkdir(exist_ok=True)
    for p,o,old,new in records:
        tmp=control/f"{time.time_ns()}-{p.name}"
        # A competing worker can claim the original shard, in which case
        # it is never re-assigned. The new path always has a distinct stamp.
        try:
            p.rename(tmp)
        except FileNotFoundError:
            continue
        try:
            assert read(tmp)==o
            o["ranks"]=[new]
            o["initial_rank"]=old
            new_path=p.with_name("-".join([p.name.split("-")[0],str(int(time.time())),*p.name.split("-")[2:]]))
            assert new_path!=p and not new_path.exists()
            meta=tmp.with_suffix(".new")
            meta.write_text(json.dumps(o)+"\n")
            meta.rename(new_path)
        except BaseException:
            if not p.exists():
                tmp.rename(p)
            raise

if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("profile",help="JSON mapping of task to [reference run, duration multiplier]")
    parser.add_argument("move",nargs="+",help="Queued formal runs only")
    parser.add_argument("--apply",action="store_true")
    args=parser.parse_args()
    assert POOL.stat().st_uid==os.getuid() and POOL.stat().st_mode&0o077==0
    costs={k:{i:sec*f for i,sec in durations(src).items()} for k,(src,f) in json.loads(args.profile).items()}
    assert all(len(costs[tag])==16 for tag in args.move)
    actions=plan(costs,args.move)
    if args.apply:
        apply(actions)
