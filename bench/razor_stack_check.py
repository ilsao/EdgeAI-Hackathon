"""Check on-wire restoration, headwise mask semantics and quantized page choice."""
import torch
from common import load_model, prefill, tokenizer
from d2o_check import load
from papers_check import wire
from prompt_audit import complete
from razor_stack_masks import complete_masked


@torch.inference_mode()
def main():
    torch.manual_seed(42)
    names = ("razor_refit", "razor_guarded", "razor_complement", "razor_complement_guarded")
    for n in (128, 4097):
        kv = [tuple(torch.randn(1,8,n,128,device="cuda",dtype=torch.bfloat16) for _ in range(2))
              for _ in range(5)]
        q = [torch.randn(1,32,32,128,device="cuda",dtype=torch.bfloat16) for _ in kv]
        for name in names:
            obj = load(name).KVCompressor(None,None)
            output = wire(obj,kv,q)
            for i,layer in enumerate(output):
                k,v = layer[:2]
                assert k.shape == v.shape and k.isfinite().all() and v.isfinite().all()
                if name.startswith("razor_complement"):
                    counts = obj.retrieval_lengths(n,len(kv))[i]
                    if len(layer) == 3:
                        mask = layer[2]
                        assert mask.dtype == torch.bool and mask.sum(-1)[0].tolist() == counts
                        assert not (k[~mask] != 0).any()
                    for h,width in enumerate(counts):
                        assert torch.equal(v[0,h,width-8:width],kv[i][1][0,h,-8:])
                else:
                    assert torch.equal(v[:,:,-8:],kv[i][1][:,:,-8:])
    model, tok = load_model(), tokenizer()
    ids = torch.tensor([[16,55,12,24,58,77,47,199,16,68,12,23,8]],device="cuda")
    _, kv, _ = prefill(model,ids[:,:10],window=1)
    padded = []
    for k,v in kv:
        # Distinct invalid columns in each head. Valid keys and values match compact cache.
        mask = torch.ones(1,8,16,device="cuda",dtype=torch.bool)
        for h in range(8):
            mask[0,h,h:h+6] = False
        pair = []
        for t in (k,v):
            out = torch.full((1,8,16,128),100,device=t.device,dtype=t.dtype)
            out[mask] = t.reshape(-1,128)
            pair.append(out)
        padded.append((*pair,mask))
    captures = []
    handle = model.lm_head.register_forward_hook(lambda _,args,out: captures.append(out.detach().float()))
    try:
        pred = complete(model,tok,kv,ids,10,4)
        baseline = list(captures)
        captures.clear()
        assert complete_masked(model,tok,padded,ids,10,4) == pred
        assert len(captures) == len(baseline)
        for x,y in zip(captures,baseline,strict=True):
            assert (x-y).abs().max() < 1 and torch.nn.functional.cosine_similarity(x,y,dim=-1).min()>.999
    finally:
        handle.remove()
    print("Passed fresh-instance decode, per-head counts and compact vs masked multi-step Qwen3 logits.",flush=True)


if __name__ == "__main__":
    main()
