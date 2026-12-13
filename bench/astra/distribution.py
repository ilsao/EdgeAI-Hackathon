"""Summary of prefix properties, without using answers or suffixes."""
from collections import defaultdict
import hashlib
import json
import numpy as np
from config import DATA,read,save
from dispatch import POOL
from regress import plan,DATA as OTHER

def describe(x,cls):
    x=x.astype(np.int64)
    def counts(x):
        _,ind,n=np.unique(x,return_inverse=True,return_counts=True)
        return n[ind]
    y=x
    rep=[]
    for j in range(4):
        digits=counts(y)
        rep.append(float((digits>=3).mean()))
        # Rolling fixed-width context hash.
        y=y*200003+y.take((np.arange(len(y))-2**j)%len(y))
    tags=cls[x]
    return [float((tags==1).mean()),float((tags==2).mean()),*rep,float((counts(x)<=2).mean()),len(x)]

def run(task,model,tok):
    from profile_kv import module
    o=module("asp_bridge").KVCompressor(model,tok)
    cls=o.tclass.numpy()
    obs=defaultdict(list)
    for root in [DATA/"dev",POOL/"results"/"lbdev"]:
        for row in read(root/"plan.json"):
            x=np.fromfile(root/(row["id"]+".ids"),dtype="<u4",count=row["cut"])
            assert hashlib.sha256(x.tobytes()).hexdigest()==row["prefix"]
            obs[row.get("kind",row.get("task"))].append(describe(x,cls))
    _,groups=plan()
    for doc,g in groups.items():
        x=np.fromfile(OTHER/(doc+".prefix"),dtype="<u4",count=g[0]["cut"])
        obs["reg_"+g[0]["task"]].append(describe(x,cls))
    result={}
    for key,group in obs.items():
        result[key]=dict(n=len(group),avg=np.round(np.mean(group,0),3).tolist(),
            spread=np.round(np.quantile(group,[.15,.85],axis=0),3).tolist())
    save(POOL/"results"/task["tag"]/"data.json",result)
