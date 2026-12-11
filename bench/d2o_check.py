"""Export standalone D2O configurations and verify against dense references."""
import importlib.util
import io
import math
import sys
from pathlib import Path

import torch
from common import ROOT

SUB = ROOT / "diagnostic_submissions"
RATES = (5,25,75)


def load(name):
    spec = importlib.util.spec_from_file_location("submission",SUB/name/"compress.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def export():
    base = (SUB/"d2o_05/compress.py").read_text()
    existing = (SUB/"full_kitty/compress.py").read_text()
    head = base[:base.index("def pack_bf16")]
    codec = base[base.index("class KVCompressor:"):base.index("    def pack_selected")]
    kitty = head.replace("import math","import struct\nimport math") + codec + '''    def pack_selected(self, pairs):
        return [encode(full_pages(pairs[i:i+4], [None]*len(pairs[i:i+4]), "kitty"), "kitty", 0, 16, 2)
                for i in range(0,len(pairs),4)]

    def decompress(self, compressed):
        return [pair for block in compressed for pair in decode(block)]


''' + existing[existing.index("def full_pages"):]
    for rate in RATES:
        for label, template in (("d2o",base),("d2o_kitty",kitty)):
            path = SUB/f"{label}_{rate:02}"/"compress.py"
            if path == SUB/"d2o_05/compress.py":
                continue
            path.parent.mkdir(exist_ok=True)
            path.write_text(template.replace("retention = 0.05",f"retention = {rate/100}"))


@torch.inference_mode()
def check_merge_reference():
    # Three removed keys select the same survivor with similarities 1, ~0.8, 0.
    # The first two pass the mean-nearest threshold. Both K and V must use the same weights.
    ref = load("d2o_05")
    key = torch.zeros(1,8,39,128,device="cuda",dtype=torch.bfloat16)
    value = torch.zeros_like(key)
    key[:,:,:,1] = 1
    key[:,:,0,1] = 0
    key[:,:,0,0] = 1
    key[:,:,4:7] = 0
    key[:,:,4,0] = 1
    key[:,:,5,0], key[:,:,5,2] = 0.8, 0.6
    key[:,:,6,3] = 1
    value[:,:,4] = 3
    value[:,:,5] = 7
    value[:,:,6] = 100
    scores = torch.zeros(8,39,device="cuda")
    out_k, out_v = ref.merge_layer(key,value,scores,36)
    sim = torch.nn.functional.normalize(key[0,0,5].float(),dim=0).bfloat16()[0].item()
    weight = math.exp(sim)
    expected_k = (math.e*(key[:,:,0].float()+key[:,:,4].float())+weight*key[:,:,5].float())/(2*math.e+weight)
    expected_v = (math.e*3+weight*7)/(2*math.e+weight)
    torch.testing.assert_close(out_k[:,:,0], expected_k.bfloat16(), rtol=0,atol=0)
    torch.testing.assert_close(out_v[:,:,0], torch.full_like(out_v[:,:,0],expected_v),rtol=0,atol=0)
    assert torch.equal(out_k[:,:,4:],key[:,:,-32:]) and torch.equal(out_v[:,:,4:],value[:,:,-32:])
    print("Verified cosine matching, threshold rejection, shared weighted K/V merge and order.")


@torch.inference_mode()
def main():
    export()
    torch.manual_seed(42)
    ref = load("d2o_05")
    for length in (1,35,36,37,129,513):
        q = torch.randn(1,32,length,128,device="cuda",dtype=torch.bfloat16)
        k,v = [torch.randn(1,8,length,128,device="cuda",dtype=torch.bfloat16) for _ in range(2)]
        scores, var = ref.attention_stats([(k,v)],[q])
        dots = q[0] @ k[0].repeat_interleave(4,0).transpose(1,2)
        masked = (dots.float()*128**-0.5).masked_fill(torch.ones(length,length,device="cuda",dtype=torch.bool).triu(1),-torch.inf)
        ref_scores = masked.softmax(-1).sum(1).reshape(8,4,length)
        torch.testing.assert_close(scores[0],ref_scores.mean(1),rtol=1e-4,atol=1e-5)
        for rate in RATES:
            selected = ref.select_cache([(k,v)],scores,var,rate/100)
            n = max(min(36,length), round(length*rate/100))
            for label in ("d2o","d2o_kitty"):
                m = load(f"{label}_{rate:02}")
                obj = m.KVCompressor(None,None)
                blob = io.BytesIO()
                torch.save(obj.compress([(k,v)],[q],{}),blob)
                blob.seek(0)
                restored=m.KVCompressor(None,None).decompress(torch.load(blob,weights_only=True))
                if label=="d2o":
                    expected=selected
                else:
                    old = load("full_kitty").KVCompressor(None,None)
                    expected=old.decompress(old.compress(selected,[q],{}))
                for x,y in zip(restored[0],expected[0]):
                    assert x.shape==(1,8,n,128) and x.isfinite().all()
                    torch.testing.assert_close(x,y,atol=0.008,rtol=0.008)
    for rate in RATES:
        b=ref.budgets([0.,1.,10.,3000.]*9,16384,rate/100)
        assert sum(b)==round(36*16384*rate/100) and min(b)>=36 and max(b)<=16384
    print("Verified full causal scores, budgets, and both codec round trips.",flush=True)


if __name__=="__main__":
    if len(sys.argv)>1 and sys.argv[1]=="merge":
        check_merge_reference()
    else:
        main()
