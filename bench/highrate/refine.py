"""Export follow-up rates, output-sensitive scoring and an optional article-wide dictionary."""
import sys
from pathlib import Path
from export import export
from paths import VARIANTS
import torch

def build(name,keep,bits,plus=False,background=0):
    export(name,keep,'q4',select='plus' if plus else 'replay')
    dest=VARIANTS / name
    p=dest/'compress.py'
    s=p.read_text()
    # Three-bit groups store eight codes in three bytes, no synthetic padding bits per code.
    s=s.replace('    if bits == 1:', '''    if bits == 3:
        lanes=x.reshape(-1,8).int()
        word=sum(lanes[:,i]<<(3*i) for i in range(8))
        return torch.stack((word.byte(),(word>>8).byte(),(word>>16).byte()),1)
    if bits == 1:''',1)
    s=s.replace('    x=torch.stack([(codes>>s)', '''    if bits==3:
        parts=codes.reshape(-1,3).int()
        word=parts[:,0]|(parts[:,1]<<8)|(parts[:,2]<<16)
        x=torch.stack([(word>>(3*i))&7 for i in range(8)],1).reshape(-1,64)
    else:
        x=torch.stack([(codes>>s)''',1)
    if bits==16:
        s=s.replace('def scalar(x,bits,is_key):','''def scalar(x,bits,is_key):
    if bits==16:
        return x.contiguous().view(torch.uint8).flatten(),x.new_empty(0,dtype=torch.float16)''')
        s=s.replace('                        x=unscalar(','''                        if bits==16:
                            x=take(2+j,m*256).contiguous().clone().view(torch.bfloat16).reshape(m,128)
                        else:
                            x=unscalar(''')
    if plus:
        s=s.replace('        for start in range(0,n,1024):','''        grams=[]
        for layer in self.model.model.layers:
            # Local compression-only temporaries. Output weights never enter assets or decompression.
            w=layer.self_attn.o_proj.weight.reshape(-1,32,128).transpose(0,1).float()
            grams.append(w.transpose(1,2)@w)
        for start in range(0,n,1024):''')
        s=s.replace('                peak=scores.new_zeros','''                value=kv[l][1][0,:,start:stop].float()[:,None]
                gram=grams[l].reshape(8,4,128,128)
                influence=((value@gram)*value).sum(-1).clamp_min(0).sqrt()
                residual_norm=h[0].float().norm(dim=-1).clamp_min(1e-6)
                peak=scores.new_zeros''')
        s=s.replace('peak=torch.maximum(peak,logits.softmax(-1)[...,skip:end].amax((1,2)))','''prob=logits.softmax(-1)[...,skip:end]
                    weighted=prob*influence[:,:,None]/residual_norm[i:i+qq.size(2)][None,None,:,None]
                    peak=torch.maximum(peak,weighted.amax((1,2)))''')
    if background:
        s=s.replace('class KVCompressor:', 'class SparseCompressor:')+(Path(__file__).parent/'dictionary.txt').read_text()
    p.write_text(s)
    a=torch.load(dest/'assets.pt',weights_only=True)
    a['config'].update(bits=bits,background=background)
    torch.save(a,dest/'assets.pt')

if __name__=='__main__':
    for item in [('plus15',.15,4,True),('zip3_15',.15,3),('plus3_15',.15,3,True),
                 ('zip3_10',.10,3),('plus3_10',.10,3,True),('zipbf15',.15,16),
                 ('dict3_10',.10,3,False,64),('dict4_10',.10,4,False,64)]:
        build(*item)
