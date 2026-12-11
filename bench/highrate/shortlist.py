"""Choose RD-screen representatives before reading downstream QA scores."""
import json,os
from pathlib import Path
import numpy as np
out=Path(os.environ['KV_WORK'])/'highrate_v1'
runs=[json.loads((out/f'screen{i}.json').read_text()) for i in range(4)]
stats={}
for name in runs[0]:
    rec=[r[name] for r in runs]
    sums=np.sum([r['energy'] for r in rec],axis=0)
    stats[name]={'ratio':sum(r['raw'] for r in rec)/sum(r['bytes'] for r in rec),
                 'nmse':(sums[::2]/sums[1::2]).tolist()}
arms=[]
for goal in (16,24,32,48,64):
    eligible=[n for n,r in stats.items() if .93*goal<=r['ratio']<=1.33*goal]
    if eligible:
        arms.append(min(eligible,key=lambda n:stats[n]['nmse'][-1]))
def best_family(prefix):
    eligible=[n for n,r in stats.items() if n.startswith(prefix) and r['ratio']>=30]
    return min(eligible,key=lambda n:stats[n]['nmse'][-1])
arms=list(dict.fromkeys(arms+[best_family('pq'),best_family('tc'),'q4_150','q4_100','q4_70','tail15','post15']))
(out/'dev.json').write_text(json.dumps({'stage':'dev','arms':arms}))
(out/'screen.json').write_text(json.dumps(stats))
print(arms)
for n,r in sorted(stats.items(),key=lambda x:x[1]['ratio']):
    print(n, round(r['ratio'],2),round(r['nmse'][-1],3))
