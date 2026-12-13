"""Prepare BF16 histories for development-only token KL diagnostics."""
import hashlib
import struct
import torch
from config import DATA,read
from common import prefill
from continuation import complete_batched
from dispatch import POOL
from transformers import DynamicCache

def ids(r,prefix=True,root=DATA/"dev"):
    n=r["cut" if prefix else "n"]
    with (root/(r["id"]+".ids")).open("rb") as f:
        b=f.read(4*n)
    assert hashlib.sha256(b).hexdigest()==r["prefix" if prefix else "sha"]
    return torch.tensor(struct.unpack(f"<{n}I",b),device="cuda")[None]

def forced(model,layers,suffix,targets,n):
    x=torch.cat([suffix,targets[:-1]])[None]
    pos=torch.arange(n,n+x.size(1),device="cuda")
    cache=DynamicCache.from_legacy_cache([pair[:2] for pair in layers])
    logits=model(input_ids=x,position_ids=pos[None],cache_position=pos,past_key_values=cache,use_cache=True,logits_to_keep=len(targets)).logits
    return logits[0].float().log_softmax(-1)

@torch.inference_mode()
def run(task,model,tok):
    plan=read(DATA/"dev/plan.json")
    for r in plan[task["part"]::task["parts"]]:
        n=r["cut"]
        x=ids(r,False)
        _,kv,_=prefill(model,x[:,:n],32)
        next_ids=[]
        with model.register_forward_hook(lambda m,a,o: next_ids.append(o.logits[0,-1].argmax())):
            text=complete_batched(model,tok,kv,x,n,r["limit"])
        suffix=x[0,n:]
        targets=torch.stack(next_ids[(len(suffix)-1)//128:])
        assert tok.decode(targets.tolist(),skip_special_tokens=True)==text
        logits=forced(model,kv,suffix,targets,n)
        torch.save(dict(targets=targets.cpu(),teacher=logits.cpu()),POOL/"results"/task["tag"]/(r["id"]+".pt"))
        del kv, logits
        print("teacher",r["id"],n,len(targets))
