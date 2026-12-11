"""Freeze previously unused LongBench contexts by ID, without inspecting scores."""
import sys,json,random,hashlib
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from common import WORK,OFFICIAL,tokenizer,prompt_ids
from prompt_audit import make_input
out=WORK/'highrate_v1'
mode=sys.argv[1] if len(sys.argv)>1 else 'initial'
confirm=mode in ('confirm','audit')
dev=json.loads((WORK/'manifest.json').read_text())
if confirm:
    dev+=json.loads((out/'holdout.json').read_text())
if mode=='audit':
    dev+=json.loads((out/'confirm-set.json').read_text())
used={r['id'] for r in dev}
tok=tokenizer()
templates=json.loads((OFFICIAL/'config/dataset2prompt.json').read_text())
limits=json.loads((OFFICIAL/'config/dataset2maxlen.json').read_text())
def digest(text):return hashlib.sha256(' '.join(text.split()).encode()).hexdigest()
seen=set()
sources={}
for task in sorted({r['task'] for r in dev}):
    sources[task]=[json.loads(line) for line in (WORK/'data'/(task+'.jsonl')).open()]
    seen.update(digest(x['context']) for x in sources[task] if x['_id'] in used)
rows=[]
rng=random.Random(593821 if mode=='audit' else 213259 if confirm else 901177)
for task,data in sources.items():
    rng.shuffle(data)
    count=0
    for item in data:
        h=digest(item['context'])
        if h in seen or item['_id'] in used:continue
        prompt=templates[task].format(**item)
        row=dict(id=item['_id'],task=task,prompt=prompt,limit=limits[task],answers=item['answers'],classes=item.get('all_classes'))
        ids,cut=make_input(tok,row,item,'original_delayed')
        if not 4096<=cut<=len(ids)<=16384:continue
        row['length']=len(ids)
        rows.append(row); seen.add(h);count+=1
        if count==(8 if confirm else 5):break
if confirm:
    # Round-robin task balance with spare rows for tasks with fewer available contexts.
    groups={t:[r for r in rows if r['task']==t] for t in sources}
    rows=[g[i] for i in range(8) for g in groups.values() if i<len(g)]
    rows=rows[:100]
assert len(rows)>=100 and len({r['id'] for r in rows})==len(rows)
rng.shuffle(rows)
(out/('audit-set.json' if mode=='audit' else 'confirm-set.json' if confirm else 'holdout.json')).write_text(json.dumps(rows[:100],ensure_ascii=False))
print('heldout',len(rows[:100]),flush=True)
