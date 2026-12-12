"""Independent synthetic check of adapter algebra and contest-prompt rotary alignment."""
import json
import os
import sys
from contextlib import ExitStack
from pathlib import Path

import torch
from torch import nn
from transformers import DynamicCache

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent))
from common import WORK,load_model,tokenizer,prefill
from evaluate import codec
from build import OUT,SOURCE

class ReferenceProjection(nn.Module):
    """The author's unmerged LoRA linear formula; the base parameters stay read-only."""
    def __init__(self,base,a,b):
        super().__init__()
        self.base=base
        self.a=a.cuda();self.b=b.cuda()
    def forward(self,x):
        y=torch.nn.functional.linear(x,self.a)
        return self.base(x)+torch.nn.functional.linear(y,self.b)*2

@torch.inference_mode()
def main():
    torch.manual_seed(17)
    tok=tokenizer();model=load_model()
    eng=codec(OUT/"variants/k10-b3-r16/compress.py",1.,model,tok)
    query=tok.encode(" Which vessel",return_tensors="pt",add_special_tokens=False)[:,:1].cuda()
    ids=tok.encode("Every vessel in the harbor carried a distinct flag. "*530,return_tensors="pt")[:,:4096].cuda()
    n=ids.size(1)
    _,kv,qs=prefill(model,ids,32)
    synth=eng.generate_restore(kv)
    src=torch.load(SOURCE,weights_only=True)
    state=src["trainable_model_state"]
    pos=torch.arange(n,n+8,device="cuda")
    with ExitStack() as clean:
        for a in state:
            if not a.endswith(".lora_a"):continue
            path=a.removesuffix(".lora_a")
            parent,name=path.rsplit(".",1);parent=model.get_submodule(parent)
            base=getattr(parent,name)
            setattr(parent,name,ReferenceProjection(base,state[a],state[path+".lora_b"]))
            clean.callback(setattr,parent,name,base)
        cache=DynamicCache.from_legacy_cache(kv)
        model.model(inputs_embeds=src["restore"]["state_dict"]["embeddings"].cuda()[None],
                    cache_position=pos,position_ids=pos[None],past_key_values=cache,use_cache=True)
        ref=torch.stack([torch.stack([t[0,:,-8:] for t in (l.keys,l.values)]) for l in cache.layers])
    assert torch.equal(ref,synth)
    packet=eng.compress(kv,qs,{"input_ids":ids})
    original=eng.unpack_original(packet[0])
    ref_layers=[]
    for i,layer in enumerate(original):
        k,v=layer[:2]
        m=layer[2] if len(layer)==3 else torch.ones_like(k[...,0],dtype=torch.bool)
        ref_layers.append((torch.cat((k,synth[i,0][None]),2),torch.cat((v,synth[i,1][None]),2),
                           torch.nn.functional.pad(m,(0,8),value=True)))
    decoded=eng.decompress(packet)
    assert all(torch.equal(x[1],y[1]) and torch.equal(x[2],y[2]) for x,y in zip(ref_layers,decoded))
    def next_logits(layers,position):
        cache=DynamicCache.from_legacy_cache([p[:2] for p in layers])
        with ExitStack() as stack:
            for p,layer in zip(layers,model.model.layers):
                mask=torch.nn.functional.pad(p[2],(0,1),value=True).repeat_interleave(4,dim=1)[:,:,None]
                def inject(mod,args,kw,mask=mask):
                    kw["attention_mask"]=mask
                    return args,kw
                stack.callback(layer.self_attn.register_forward_pre_hook(inject,with_kwargs=True).remove)
            step=torch.tensor([position],device="cuda")
            return model(input_ids=query,cache_position=step,position_ids=step[None],past_key_values=cache,
                        attention_mask={"full_attention":None},use_cache=True,logits_to_keep=1).logits.float().flatten()
    a=next_logits(ref_layers,n+8); b=next_logits(decoded,n)
    prob=a.softmax(0)
    kl=float(prob@(a.log_softmax(0)-b.log_softmax(0)))
    assert kl<.01
    assert not any(m._forward_hooks or m._forward_pre_hooks for m in model.modules())
    report=dict(job=os.environ["SLURM_JOB_ID"],tokens=n,reference_kv_equal=torch.equal(ref,synth),
                synthetic_elements=ref.numel(),native_top1=a.argmax().item(),contest_top1=b.argmax().item(),
                native_contest_kl=kl,max_logit_error=(a-b).abs().max().item(),hooks_left=0)
    (OUT/"verification.json").write_text(json.dumps(report,indent=2)+"\n")
    print(report)

if __name__=="__main__":main()
