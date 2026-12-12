"""Probe held-aside continuation attention after selecting and coding the article."""
import io
import json
import os
from pathlib import Path

import torch

from evaluate_stack import HERE, ROOT, article, codec, load_model, prefill, tokenizer


def energy(engine, kv, restored, scores, q):
    n = kv[0][0].size(2)
    sums = torch.zeros(4, 2, dtype=torch.float64, device="cuda")
    rows = engine.layout(n)
    for l in range(0,len(kv),4):
        for h,(width,repeat) in enumerate(rows[l]):
            ix = engine.indices(scores[l,h],width,repeat)
            if repeat and engine.cfg["stage"] == "joint":
                ix = torch.cat((ix[:4], torch.arange(4,4+repeat,device=ix.device), ix[4:]))
            k,v = (x[0,h].float() for x in kv[l])
            layer = restored[l]
            if len(layer) == 3:
                assert layer[2][0,h].sum().item() == len(ix)
            ka,va = (x[0,h,:len(ix)].float() for x in layer[:2])
            query = q[l][0,4*h:4*h+4].reshape(-1,128).float()
            logits = query @ k.T / 128**.5
            z = query @ ka.T / 128**.5
            pairs = ((k[ix],ka), (v[ix],va), (logits[:,ix],z),
                     (logits.softmax(-1) @ v,z.softmax(-1) @ va))
            for i,(source,decoded) in enumerate(pairs):
                sums[i,0] += (source-decoded).square().sum(dtype=torch.float64)
                sums[i,1] += source.square().sum(dtype=torch.float64)
    return sums.cpu().tolist()


@torch.inference_mode()
def main():
    winner=json.loads((HERE/"results/frozen.json").read_text())["winner"]
    tok = tokenizer()
    total = torch.cuda.get_device_properties(0).total_memory
    torch.cuda.set_per_process_memory_fraction(min(1.,30*2**30/total))
    model = load_model()
    arms = ("g1",winner,"g3_old","g3_no_razor","g3_dense","g3_int4")
    records = []
    for i,n in enumerate([4096,8192,12288,16384]):
        full = tok((article(714+i)+"\n")*8,return_tensors="pt").input_ids[:,:n+16].cuda()
        assert full.shape == (1,n+16)
        ids = full[:,:n]
        _,kv,q = prefill(model,ids,window=32)
        scores, encoded = {}, {}
        for name in arms:
            path = ROOT/"highrate/kvzip_stack"/name/"deflate/compress.py"
            enc = codec(path,1,model,tok)
            method = enc.cfg["selector"]
            if method not in scores:
                scores[method] = enc.score(kv,q,{"input_ids":ids,"context_length":n})
            packet = enc.pack_fields(*enc.raw(kv,q,scores[method]))
            buf = io.BytesIO()
            torch.save(packet,buf)
            encoded[name] = (path,buf,method)
            del packet
        _,probe_kv,probe = prefill(model,full,window=16)
        del probe_kv
        for name,(path,buf,method) in encoded.items():
            buf.seek(0)
            dec = codec(path,1,None,None)
            restored = dec.decompress(torch.load(buf,weights_only=True))
            measures = energy(dec,kv,restored,scores[method],probe)
            records.append(dict(arm=name,n=n,seed=714+i,energy=measures))
            del restored
        del kv,q,scores,encoded,probe
    (HERE/"results/distortion.json").write_text(json.dumps(dict(
        job=os.environ["SLURM_JOB_ID"], order=["retained_K","retained_V","retained_logits","full_attention_output"],
        records=records),indent=2))


if __name__ == "__main__":
    main()
