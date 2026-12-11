"""Materialize each contest package from the independently trained universal assets."""
import os
from pathlib import Path
from shutil import copyfile
import torch
if __package__:
    from .paths import ROOT, VARIANTS
else:
    from paths import ROOT, VARIANTS

OUT=Path(os.environ["KV_WORK"])/"highrate_v1"

def export(name,keep,method,select='replay',pre=True):
    dest=VARIANTS / name
    dest.mkdir(parents=True, exist_ok=True)
    assets={}
    group={'pq4':4,'pq8':8}.get(method, -1 if method.startswith('tc') else 0)
    if group:
        parts=[torch.load(OUT/f'book{i}.pt',weights_only=True) for i in range(36)]
        for key in ('basis','mean'):
            assets[key]=torch.stack([p[key] for p in parts])
        if group>0:
            assets['scale']=torch.stack([p['scale'] for p in parts])
            assets['book']=torch.stack([p[str(group)] for p in parts])
        else:
            tc=[torch.load(OUT/f'tc{i}.pt',weights_only=True) for i in range(36)]
            for key in ('1','2','4'):
                assets[key]=torch.stack([p[key] for p in tc])
            assets['rate']=torch.stack([p['bits'+method[2:]] for p in tc])
    assets['config']=dict(keep=keep,group=group,bits=2 if method=='q2' else 4,select=select,pre=pre)
    copyfile(ROOT/'highrate/template/compress.py',dest/'compress.py')
    torch.save(assets,dest/'assets.pt')
    assert (dest/'assets.pt').stat().st_size<=100*1024**2
    return name
if __name__=='__main__':
    for method,keep in (('q4',.24),('q4',.15),('q4',.10),('q4',.07),('q4',.055),
                         ('q2',.22),('q2',.14),('pq4',.3),('pq4',.18),('pq8',.35),('pq8',.22),
                         ('tc2',.25),('tc1',.35),('tc0.5',.5),('tc1',1),('pq8',1),('q4',1)):
        print(export(f'{method}_{round(keep*1000)}',keep,method),flush=True)
    print(export('tail15',.15,'q4',select='tail'))
    print(export('post15',.15,'q4',pre=False))
