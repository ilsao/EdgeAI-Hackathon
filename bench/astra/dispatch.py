"""Submit named experiments to an existing Slurm array via a private directory."""
import argparse
import json
import os
from pathlib import Path
import re
import time

_name = os.environ.get("ASTRA_POOL", "astra-v1")
if not re.fullmatch(r"[a-zA-Z0-9][a-zA-Z0-9_-]*", _name):
    raise ValueError("Invalid ASTRA_POOL")
POOL = Path(os.environ["KV_WORK"]) / _name
def submit(tag,kind,parts=16,which="0-15",priority=50,**kw):
    assert re.fullmatch("[a-z0-9_]+",tag) and 1<=parts<=512
    assert kind in ("teacher","screen","stats","study","probe","profile_kv","summary","formal","stress","verify","train","audit","events")
    assert POOL.stat().st_uid==os.getuid() and not POOL.stat().st_mode & 0o077
    ranks=[]
    for item in which.split(","):
        ends=list(map(int,item.split("-")))
        ranks.extend(range(ends[0],ends[-1]+1))
    assert ranks and min(ranks)>=0 and max(ranks)<16
    spec=dict(tag=tag,kind=kind,parts=parts,ranks=ranks,priority=priority,**kw)
    d=POOL/"results"/tag
    d.mkdir(mode=0o700)
    (d/"run.json").write_text(json.dumps(spec,indent=2)+"\n")
    stamp=int(time.time())
    for i in range(parts):
        path=POOL/"queued"/f"{priority:03d}-{stamp}-{tag}-{i:03d}.json"
        tmp=path.with_suffix(".tmp")
        tmp.write_text(json.dumps(dict(spec,part=i,ranks=[ranks[i%len(ranks)]]))+"\n")
        tmp.rename(path)
    print(tag,kind,parts,which,priority)
if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("tag")
    p.add_argument("kind")
    p.add_argument("parts",type=int)
    p.add_argument("options",nargs="?",default="{}")
    p.add_argument("-r",default="0-15")
    p.add_argument("-p",type=int,default=50)
    a=p.parse_args()
    submit(a.tag,a.kind,a.parts,a.r,a.p,**json.loads(a.options))
