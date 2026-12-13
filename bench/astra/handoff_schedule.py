"""Use previous elapsed times to dispatch only unopened prompt handoff shards.

No model or scoring dependencies. All original inputs, parts and boundaries
remain fixed. Use --apply to atomically move work between resident ranks.
"""
import argparse
import os
import time
from balance import apply,read,POOL

def estimate():
    jobs=POOL/"results"
    trial=read(jobs/"handoff/run.json")
    reference=read(jobs/"certfull/run.json")
    assert trial["op"]=="handoff" and trial["parts"]==32 and not trial["short_only"]
    assert trial["split"]==reference["split"]=="lb" and reference["parts"]==16
    assert all("seed" not in item and "kinds" not in item for item in (trial,reference))
    # With identical shuffling, each previous shard splits into even / odd rows.
    cost=[5.]*32
    for i in range(16):
        report=read(jobs/"certfull"/f"{i}.json")
        for j,row in enumerate(report["rows"]):
            t=row["bf16"]["pre"]+3*row["bf16"]["decode"]
            for name in trial["names"]:
                item=row["cost"][name]
                t+=item["total"]-item["pre"]+2*item["decode"]
            cost[i+16*(j%2)]+=t
    return cost

def plan(waiting):
    cost=estimate()
    tasks=[]
    load=[0.]*16
    now=time.time()
    for path in sorted((POOL/"active").glob("*.json")):
        try:
            item=read(path)
        except FileNotFoundError:continue
        rank=item["ranks"][0]
        beat=read(POOL/"beats"/f"{rank}.json")
        age=now-beat["time"] if beat["name"]==path.stem else 0.
        if item["tag"]=="handoff":
            load[rank]+=max(5,cost[item["part"]]-age)
        elif item["tag"]=="legacy1" and waiting:
            load[rank]+=max(5,waiting-age)
    for path in (POOL/"queued").glob("*-handoff-*.json"):
        try:
            item=read(path)
        except FileNotFoundError:continue
        assert item["tag"]=="handoff" and item["kind"]=="stats"
        tasks.append((cost[item["part"]],path,item))
    assigned=load.copy()
    moves=[]
    for duration,path,item in sorted(tasks,reverse=True):
        current=item["ranks"][0]
        assigned[current]+=duration
        rank=min(range(len(load)),key=load.__getitem__)
        load[rank]+=duration
        if rank!=current:moves.append((path,item,current,rank))
    print("Open parts",len(tasks),"before",list(map(round,assigned)),"after",list(map(round,load)))
    return moves if max(load)+5<max(assigned) else []

if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--legacy",type=int,default=0,help="Estimated total seconds per active legacy shard")
    parser.add_argument("--apply",action="store_true")
    args=parser.parse_args()
    assert POOL.stat().st_uid==os.getuid() and not POOL.stat().st_mode&0o077
    moves=plan(args.legacy)
    if args.apply:
        apply(moves)
        print("Moved",len(moves))
