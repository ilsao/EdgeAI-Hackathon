"""Freeze three development-selected packages and a control before any held-out scoring."""
import json,os
from pathlib import Path
from report import DEST
from paths import codec_directory
out=Path(os.environ['KV_WORK'])/'highrate_v1'
stats=json.loads((DEST/'dev.json').read_text())
# Use the single-question deadline in development when choosing submission candidates.
base='razor_guarded'
stable=[n for n,d in stats.items() if d['perf']>=98 and d['worst']<60 and d['peak']<30]
passing=[n for n,d in stats.items() if d['perf']>=95 and d['worst']<60 and d['peak']<30]
safe=max((n for n in stable if stats[n]['ratio']<=36),key=lambda n:stats[n]['interval'][0],default=base)
fastest_compression=lambda n:stats[n]['ratio']
comp=max((n for n in stable if n!=safe),key=fastest_compression,default=None)
if comp is None:
    comp=max((n for n in passing if n!=safe),key=fastest_compression,default='q4_150')
higher=[n for n in passing if n not in (safe,comp) and stats[n]['ratio']>stats[comp]['ratio']]
if higher:
    extreme=max(higher,key=fastest_compression)
else:
    frontier=[n for n,d in stats.items() if n not in (safe,comp) and d['ratio']>stats[comp]['ratio']]
    if frontier:
        extreme=max(frontier,key=lambda n:stats[n]['perf'])
    else:
        extreme=comp
        others=[n for n in passing if n not in (safe,extreme)]
        comp=max(others or [n for n in stats if n not in (safe,extreme)],key=fastest_compression)
assert len({safe,comp,extreme})==3
roles={'conservative':safe,'competitive':comp,'extreme':extreme}
cfg={'stage':'holdout','roles':roles,'arms':list(dict.fromkeys([base,*roles.values(),'pq4_180']))}
(out/'final.json').write_text(json.dumps(cfg,indent=2))
(DEST/'frozen-candidates.json').write_text(json.dumps(cfg,indent=2))
print(roles)

# Package the exact evaluated files before opening held-out scores.
from shutil import copyfile
import hashlib
from report import ROOT
manifest={}
for role,name in roles.items():
    src=codec_directory(name)
    dest=ROOT/'highrate'/'candidates'/role
    dest.mkdir(parents=True,exist_ok=True)
    manifest[role]={'arm':name}
    for f in ('compress.py','assets.pt'):
        copyfile(src/f,dest/f)
        manifest[role][f]=hashlib.sha256((dest/f).read_bytes()).hexdigest()
(DEST/'submission-hashes.json').write_text(json.dumps(manifest,indent=2))
