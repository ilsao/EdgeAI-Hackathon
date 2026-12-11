from pathlib import Path
import torch
from export import OUT, export
from paths import VARIANTS
parts=[torch.load(OUT/f'book{i}.pt',weights_only=True) for i in range(36)]
weights={k:torch.stack([p[k] for p in parts]) for k in ('scale','mean','basis')}
for d in (4,8):
    weights['pq'+str(d)]=torch.stack([p[str(d)] for p in parts])
for name,keep,bits in [('rd25',.25,1.55),('rd18',.18,1.55),('rd13',.13,1.55)]:
    export(name,keep,'q4')
    dest=VARIANTS / name
    p=dest/'compress.py'
    p.write_text(p.read_text().replace('class KVCompressor:', 'class BaseCodec:')+(Path(__file__).parent/'rd.txt').read_text())
    a=torch.load(dest/'assets.pt',weights_only=True)
    a.update(weights)
    a['config'].update(rd=True,target_bpe=bits)
    torch.save(a,dest/'assets.pt')
    assert (dest/'assets.pt').stat().st_size<=100*1024**2
for name,keep in [('pq4_250',.25),('pq4_130',.13),('pq4_165',.165),('pq4_155',.155)]:
    export(name,keep,'pq4')

# Transfer only the output-sensitive selector. Both PQ books and retention match controls.
from refine import build
for name,keep in [('pluspq_165',.165),('pluspq_130',.13)]:
    build(name,keep,4,plus=True)
    dest=VARIANTS / name
    base=torch.load(VARIANTS / f'pq4_{round(1000*keep)}'/'assets.pt',weights_only=True)
    base['config']['select']='plus'
    torch.save(base,dest/'assets.pt')
