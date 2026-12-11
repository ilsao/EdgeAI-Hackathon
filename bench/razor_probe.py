"""Detect retrieval heads with a repeated random sequence independent of LongBench."""
from pathlib import Path
import torch
from common import ROOT, WORK, load_model, prefill, tokenizer

@torch.inference_mode()
def main():
    model,tok = load_model(),tokenizer()
    size = 2500
    ids = torch.randperm(tok.vocab_size,generator=torch.Generator().manual_seed(42))
    allowed = ~torch.isin(ids,torch.tensor(tok.all_special_ids))
    prompt = ids[allowed][:size].repeat(4)[None].cuda()
    _,kv,qs = prefill(model,prompt,window=0)
    length = prompt.size(1)
    pos = torch.arange(length,device="cuda")
    scores = torch.zeros(36,32,2,device="cuda")
    for layer,((k,_),q) in enumerate(zip(kv,qs,strict=True)):
        for start in range(size,length,128):
            end=min(start+128,length)
            t=pos[start:end]
            local=q[0,:,start:end].reshape(8,-1,128)
            dots=(local @ k[0,:,:end].transpose(1,2)).reshape(32,len(t),end).float()*128**-0.5
            prob=dots.masked_fill(pos[:end] > t[:,None],-torch.inf).softmax(-1)
            for shift in (0,1):
                for repeat in (1,2,3):
                    target=t-repeat*size+shift
                    valid=(t-repeat*size)>=0
                    matched=prob.gather(2,target.clamp_min(0)[None,:,None].expand(32,-1,1))
                    scores[layer,:,shift]+=(matched.squeeze(2)*valid).sum(1)
    scores /= length-size
    marked=torch.zeros(36*32,device="cuda",dtype=torch.bool)
    for metric,frac in ((0,.01),(1,.14)):
        marked[scores[:,:,metric].flatten().argsort(descending=True,stable=True)[:round(marked.numel()*frac)]]=True
    mask=marked.reshape(36,8,4).any(-1).cpu()
    for arm in ("razor","razor_kitty"):
        torch.save({"retrieval":mask},ROOT/"diagnostic_submissions"/arm/"assets.pt")
    print("synthetic seed=42, 2500 distinct tokens x4; query heads", marked.sum().item(),
          "KV retrieval heads",mask.sum().item(),"/288",flush=True)

if __name__=="__main__":
    main()
