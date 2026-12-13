"""Development ablation upper bounds, using the uncompressed prefix. Never submittable."""
import random
import time
import torch
from common import prefill
from config import DATA,read,save
from dispatch import POOL
from teacher import ids
from screen import score,clock
from profile_kv import module

@torch.inference_mode()
def run(task,model,tok):
    plan=read(DATA/"dev/plan.json")
    random.Random(41845).shuffle(plan)
    mod=module("asp_repeat")
    obj=mod.KVCompressor(model,tok)
    for r in plan[:task.get("stop",96)][task["part"]::task["parts"]]:
        started=clock()
        n=r["cut"]
        x=ids(r)
        _,kv,q=prefill(model,x,32)
        data=torch.load(POOL/"results/replay"/(r["id"]+".pt"),weights_only=True,map_location="cuda")
        obj.importance=lambda *_:data["scores"]
        packet=obj.encode_packet(kv,q,dict(input_ids=x,context_length=n),False)
        restored=obj.decompress(packet)
        keep=mod.coded_mask(obj.inner_packet(packet[0]))
        entries={}
        for trial in task.get("trials",["base","selK","selV","selKV","restK","restV","restKV","evict"]):
            start=clock()
            layers=[]
            for i,((k,v),(kh,vh,m)) in enumerate(zip(kv,restored)):
                high=keep[i][None,:,:,None]
                use=high if trial.startswith("sel") else ~high
                key=torch.where(use,k,kh) if "K" in trial else kh
                val=torch.where(use,v,vh) if "V" in trial else vh
                visible=keep[i][None] if trial=="evict" else m
                layers.append((key,val,visible))
            record=score(model,tok,layers,r,True)
            entries[trial]=dict(raw=0,size=1,enc=clock()-start,dec=0,**record)
            del layers
        save(POOL/"results"/task["tag"]/(r["id"]+".json"),dict(id=r["id"],kind=r["kind"],length=n,bin=r["bin"],results=entries))
        print("diagnostic",r["id"],r["kind"],n,round(clock()-started,2),[round(v["kl"],3) for v in entries.values()])
        del kv,q,restored
