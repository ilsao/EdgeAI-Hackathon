"""Fuse independent synthetic calibration runs. No benchmark input needed."""
import hashlib
import json
from pathlib import Path
from build import HERE,base,materialize,swap

def program(coeff,source=None):
    code=base() if source is None else source
    code=swap(code,'    reserve = 24','''    reserve = 0
    use_price = 1.0
    use_scale = 1.0
    gain_k = 1.0
    gain_v = 1.0
    freq_weight = 0.
    edge_boost = 1.
    window_boost = 0.
    log_repeat = 0.''')
    code=swap(code,'    residual_budget = 239','    residual_budget = 291')
    code=swap(code,'        self.model, self.tok = model, tokenizer',
    '''        self.model, self.tok = model, tokenizer
        self.cal = torch.tensor('''+repr(coeff)+''', device="cuda").view(5,36,8)''')
    code=swap(code,'        rank = rank * boost','''        if self.freq_weight or self.log_repeat:
            ix = ids.flatten()
            _, index, counts = torch.unique(ix, return_counts=True, return_inverse=True)
            freq = counts[index].float()
            freq = freq.log() - freq.log().mean()
            boost *= (-self.freq_weight * freq).clamp(-2,2).exp()
            if self.log_repeat:
                pairs = ix.roll(1) * 200000 + ix
                _, index, counts = torch.unique(pairs, return_counts=True, return_inverse=True)
                rel = (counts[index].float().log() - freq)
                boost *= (-self.log_repeat * (rel-rel.mean())).clamp(-2,2).exp()
        if self.window_boost:
            boost *= (1. + self.window_boost * (boost.roll(1) > 1).float())
        rank = rank * boost * (self.use_price * self.cal[0,:,:,None]).exp()''')
    code=swap(code,'        return self.affine(layers)','''        layers = self.affine(layers)
        if self.use_scale:
            flag = core[0][0][3]
            bits = np.frombuffer(zlib.decompress(flag.numpy()), dtype=np.uint8)
            mask = torch.from_numpy(np.unpackbits(bits).reshape(36,8,-1)).cuda().bool()
            scale = (0.12*self.use_scale*self.cal[1:].tanh()).exp().bfloat16()
            for i, pair in enumerate(layers):
                for j, x in enumerate(pair[:2]):
                    mult = torch.where(mask[i,:,4:-4], scale[j+2,i,:,None], scale[j,i,:,None])
                    x[0,:,4:-4] *= mult[:,:,None]
        return layers''')
    return code

def export(tag,out,name,epoch=-1):
    import torch
    data=torch.stack([torch.load(out/tag/f"{p}.pt",weights_only=True)[epoch] for p in range(16)])
    avg=data.mean(0)
    print("std",avg.std((1,2)), "within",data.std(0).mean((1,2)))
    print("priority",[(int(i//8),int(i%8),round(float(avg[0].flatten()[i]),3)) for i in avg[0].flatten().topk(30).indices])
    values=[round(float(x),6) for x in avg.flatten()]
    meta=dict(run=tag,epoch=epoch,inputs=[hashlib.sha256((out/tag/f"{p}.pt").read_bytes()).hexdigest() for p in range(16)],coeff=values)
    (HERE/f"{name}.json").write_text(json.dumps(meta,indent=2)+"\n")
    materialize(name,program(values))

if __name__=="__main__":
    import sys
    name=sys.argv[1]
    materialize(name,program(json.loads((HERE/f"{name}.json").read_text())["coeff"]))
