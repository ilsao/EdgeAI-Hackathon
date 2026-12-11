"""Compare packed Razor+MixKVQ to the original MixKVQ codec, head by head."""
import torch
from d2o_check import load
from papers_check import wire


@torch.inference_mode()
def main():
    torch.manual_seed(42)
    obj = load("razor_mixkvq").KVCompressor(None, None)
    reference = load("full_mixkvq").KVCompressor(None, None)
    razor = load("razor_kitty").KVCompressor(None,None)
    assert obj.heads == razor.heads and sum(map(sum,obj.heads)) == 77
    assert obj.query_window == reference.query_window == 32 and obj.recipe == reference.recipe
    for n in (7,79,4005,4129):
        layers = 5
        pairs = [tuple(torch.randn(1,8,n,128,device="cuda",dtype=torch.bfloat16)
                       for _ in range(2)) for _ in range(layers)]
        queries = [torch.randn(1,32,min(n,32),128,device="cuda",dtype=torch.bfloat16)
                   for _ in pairs]
        output = wire(obj,pairs,queries)
        end = n - obj.recent(n)
        for layer,(pair,q,restored) in enumerate(zip(pairs,queries,output,strict=True)):
            for retrieval in set(obj.heads[layer]):
                shrink = not retrieval and end > 4
                reduced = pair
                if shrink:
                    reduced = tuple(torch.cat((x[:,:,:4],x[:,:,4:end].float().mean(2,keepdim=True).bfloat16(),
                                               x[:,:,end:]),dim=2) for x in pair)
                gold, = reference.decompress(reference.compress([reduced],[q],{}))
                for x,y in zip(gold,restored,strict=True):
                    if shrink:
                        x = torch.cat((x[:,:,:4],x[:,:,4:5].expand(-1,-1,end-4,-1),x[:,:,5:]),dim=2)
                    heads = [h for h,val in enumerate(obj.heads[layer]) if val==retrieval]
                    assert torch.equal(x[:,heads],y[:,heads]), (layer,n,retrieval)
    print("Passed original GQA query routing, short/long windows, compensation and exact MixKVQ reference.",flush=True)


if __name__ == "__main__":
    main()
