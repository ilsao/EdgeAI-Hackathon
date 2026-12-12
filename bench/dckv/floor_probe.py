"""Test whether a wider representation with sparse weak components can close the rate gap."""
import hashlib
import io
import json
import os
import shutil
import sys
import sysconfig
from pathlib import Path

import torch
import torch.nn.functional as F

from train import HERE,OUT,example,load_model,logits,prefill,tokenizer
from compress import KVCompressor


@torch.inference_mode()
def main():
    tok,model=tokenizer(),load_model()
    generator=torch.Generator().manual_seed(34971)
    examples=[]
    for i,n in enumerate((4096,8192)):
        if i==0:
            kv,suffix,teacher,_,digest=example(model,tok,17009,n)
            kv=[(k.cuda(),v.cuda()) for k,v in kv]
        else:
            # Real stdlib implementation from a single long module, with its own continuation.
            source=Path(sysconfig.get_path("stdlib"))/"_pydecimal.py"
            tokens=tok(source.read_text(),return_tensors="pt").input_ids
            offset=torch.randint(0,tokens.size(1)-n-32,(1,),generator=generator).item()
            ids=tokens[:,offset:offset+n+32].cuda()
            digest=hashlib.sha256(ids.cpu().numpy().tobytes()).hexdigest()
            _,kv,_=prefill(model,ids[:,:n],window=1)
            suffix=ids[:,n:];teacher=logits(model,kv,suffix)
        examples.append((kv,suffix.cuda(),teacher.cuda().log_softmax(-1),digest))
    results=[]
    def trial(name,factor):
        state=torch.load(OUT/"tensor"/name/"kl64/assets.pt",weights_only=True)
        step=state["params"]["log_step"].float()
        if factor:
            state["params"]["log_step"]=torch.maximum(step,step.mean(-1,keepdim=True)+torch.tensor(factor).log()).half()
        engine=KVCompressor.__new__(KVCompressor)
        engine.init_from(state)
        records=[]
        for kv,suffix,lp,h in examples:
            packet=engine.compress(kv,None,{})
            buf=io.BytesIO();torch.save(packet,buf)
            buf.seek(0)
            pairs=engine.decompress(torch.load(buf,weights_only=True,map_location="cpu"))
            student=logits(model,pairs,suffix).log_softmax(-1)
            kl=float(F.kl_div(student,lp,log_target=True,reduction="batchmean"))
            records.append(dict(raw=sum(t.nbytes for layer in kv for t in layer),bytes=buf.tell(),kl=kl,hash=h))
            del pairs,packet,buf,student
        return dict(name=name,factor=factor,ratio=sum(v["raw"] for v in records)/sum(v["bytes"] for v in records),probes=records),state
    control,_=trial("j64",0)
    results.append(control)
    candidates=[]
    for name in ("j128","j192"):
        for factor in (2,3,4,6,8,12):
            observed,_=trial(name,factor)
            results.append(observed)
            if observed["ratio"]>=30 and all(v["kl"]<w["kl"] for v,w in zip(observed["probes"],control["probes"])):
                candidates.append(observed)
    winner=None
    if candidates:
        # Prefer the point closest to the actual J64 rate, then lower summed KL.
        winner=min(candidates,key=lambda v:(abs(v["ratio"]-control["ratio"]),sum(x["kl"] for x in v["probes"])))
        _,state=trial(winner["name"],winner["factor"])
        dest=OUT/"tensor"/"wide"/"floor"
        dest.mkdir(parents=True,exist_ok=True)
        torch.save(state,dest/"assets.pt");shutil.copyfile(HERE/"compress.py",dest/"compress.py")
    (OUT/"floors.json").write_text(json.dumps(dict(job=os.environ["SLURM_JOB_ID"],records=results,winner=winner),indent=2))
    print("control",control,"winner",winner,flush=True)

if __name__=="__main__":main()
