"""Check past-only copy parents and exact payload recovery, on development data."""
import io,zlib
import torch
from profile_kv import module
from common import prefill
from teacher import ids
from config import DATA,read,save
from dispatch import POOL

def compare(a,b):
    (f,s),ex=a[0]
    (g,t),ey=b[0]
    def num(x,y):
        assert x.shape==y.shape and x.dtype==y.dtype
        return int((x.cpu()!=y.cpu()).sum())
    assert f[0]==g[0]
    for x,y in zip((f[1],f[2],*s,*ex,*a[1]),(g[1],g[2],*t,*ey,*b[1])):
        assert num(x,y)==0
    for j in [3,6]:
        assert zlib.decompress(f[j].numpy())==zlib.decompress(g[j].numpy())
    return [num(f[j],g[j]) for j in [4,5]]

@torch.inference_mode()
def run(task,model,tok):
    out=POOL/"results"/task["tag"]
    plan=read(DATA/"dev/plan.json")
    base=module("asp_sail")
    fixed=module("asp_tideway")
    obj=fixed.KVCompressor(model,tok)
    obj.base_decode
    res=[]
    for i in range(task["part"],task.get("count",16),task["parts"]):
        r=plan[i]
        x=ids(r)
        n=x.size(1)
        _,kv,q=prefill(model,x,32)
        data=torch.load(POOL/"results/replay"/(r["id"]+".pt"),weights_only=True,map_location="cuda")
        obj.importance=lambda *_:data["scores"]
        payload,coeff=obj.encode_packet(kv,q,dict(input_ids=x,context_length=n),False)
        del kv,q,data
        fields,side=payload[0][0]
        records={}
        for mod in [base,fixed]:
            p,c=mod.previous_rows(side,fields[3])
            bad=int(((p>=torch.arange(len(p),device=p.device)[:,None]) & (c!=72)).sum())
            if mod is fixed:
                assert bad==0
            pkt=(mod.fast_wire(obj,payload),None,"parallel"),coeff
            f=io.BytesIO()
            torch.save(pkt,f)
            dec=mod.unpack_exact(obj,(pkt[0][0],None))[0]
            change=compare(payload,dec)
            if mod is fixed:
                assert max(change)==0
            records[mod.__name__]=dict(bad=bad,parents=int((c!=72).sum()),errors=change,size=f.tell())
            del p,c,dec
        res.append(dict(n=n,details=records))
        save(out/(str(task["part"])+".json"),res)
        print("wire check",n,records)
        del payload,pkt,coeff,fields,side
