"""Diagnostic only. Hold the actual packet fixed while changing output calibration."""
import torch
import io,hashlib
from collections import defaultdict
from config import save,read,sha
from dispatch import POOL
from common import prefill
from continuation import complete_batched
from profile_kv import module
import regress

@torch.inference_mode()
def run(task,model,tok):
    manifest,groups=regress.plan()
    out=POOL/"results"/task["tag"]
    names=task["names"]
    part=task["part"]
    shards=[read(POOL/"results"/"guard3"/f"{i}.json") for i in range(16)]
    lookup={r["id"]:r for f in shards for r in f["rows"] if r["kind"]=="quality"}
    selected=[(k,g) for k,g in groups.items() if g[0]["task"]=="quality"]
    objects={}
    for name in names:
        mod=module(name)
        objects[name]=(mod,mod.KVCompressor(model,tok))
    rows=[]
    for doc,group in selected[part::task["parts"]]:
        print(task["tag"],doc,flush=True)
        n=group[0]["cut"]
        prefix=torch.tensor([regress.token_bytes(group[0],True)],device="cuda")
        _,kv,q=prefill(model,prefix,32)
        info=dict(input_ids=prefix,context_length=n)
        leader=next(iter(objects.values()))[1]
        scores=type(leader).importance(leader,kv,q,info)
        for name,(mod,obj) in objects.items():
            obj.importance=lambda *_:scores.clone()
            packet=obj.compress(kv,q,info)
            data=io.BytesIO()
            torch.save(packet,data)
            digest=hashlib.sha256(data.getbuffer()).hexdigest()
            origin=lookup[group[0]["id"]]["cost"].get(name,{})
            base=obj.dynamic_gain
            obj.dynamic_gain=0.
            layers=obj.decompress(packet)
            obj.dynamic_gain=base
            mask=mod.coded_mask(obj.inner_packet(packet[0]))
            for gain in task.get("gains",[0,.8,1.45,1.65,2.3]):
                trial=mod.corrected(layers,mask,obj.dynamic*gain) if gain else [p[:2] for p in layers]
                for r in group:
                    x=torch.tensor([regress.token_bytes(r,False)],device="cuda")
                    text=complete_batched(model,tok,trial,torch.nn.functional.pad(x,(n,0)),n,r["limit"])
                    rows.append(dict(doc=doc,key=r["id"],index=r["index"],name=name,gain=gain,official_gain=gain==base,
                                     bytes=len(data.getbuffer()),same=digest==origin.get("sha256"),digest=digest,text=text))
                del trial
            del layers
        del kv,q
    import pyarrow.parquet as pq
    path=regress.DATA.parent/("quality-"+manifest["quality_revision"]+".parquet")
    assert sha(path)==manifest["quality_sha256"]
    gold=pq.read_table(path,columns=["gold_label"])["gold_label"].to_pylist()
    for row in rows:
        value=row.pop("text").strip().casefold()
        row["hit"]=value=="abcd"[int(gold[row["index"]])-1]
        row["invalid"]=value not in {"a","b","c","d"}
        prev=lookup[row["key"]]["scores"]
        row["base"]=bool(prev["matched"]["score"])
        row["reproduced"]=row["hit"]==prev.get(row["name"],{}).get("score")
    save(out/f"{part}.json",rows)
    paths=[out/f"{i}.json" for i in range(task["parts"])]
    if all(p.exists() for p in paths):
        groups=defaultdict(list)
        for path in paths:
            for r in read(path):
                groups[r["name"],r["gain"]].append(r)
        result=defaultdict(dict)
        for (name,gain),v in groups.items():
            assert len(v)==340
            result[name][str(gain)]=[sum(r["hit"] for r in v),sum(r["hit"] and r["base"] for r in v),sum(r["invalid"] for r in v),
                                    len({r["doc"] for r in v if r["same"]}),sum(r["reproduced"] for r in v) if v[0]["official_gain"] else None]
        save(out/"summary.json",result)
