"""Generate reproducible per-task aggregates, component sizes and a 3-objective frontier."""
import argparse,csv,json,os,sys
from pathlib import Path
import numpy as np

if __package__:
    from .paths import ROOT, codec_directory
else:
    from paths import ROOT, codec_directory

OUT=Path(os.environ['KV_WORK'])/'highrate_v1'
DEST=ROOT/'bench/highrate/results'
def load(job):
    rows=[r for i in range(16) for r in json.loads((OUT/job/f'{i}.json').read_text())]
    assert len(rows)==100 and len({r['id'] for r in rows})==100 and all(r['job']==job for r in rows)
    return rows
def summary(rows,name):
    items=[r[name] for r in rows]
    size=sum(it['bytes'] for it in items)
    times=np.array([it['total_s'] for it in items])
    ref=sum(r['ref_score'] for r in rows)
    data=dict(ratio=sum(r['raw'] for r in rows)/size,perf=100*sum(it['score'] for it in items)/ref,
              retrieval=sum(r[name]['score'] for r in rows if r['task'].startswith('passage_retrieval')),
              retrieval_n=sum(r['task'].startswith('passage_retrieval') for r in rows),
              mean=times.mean(),p95=np.percentile(times,95),worst=times.max(),timeouts=int(sum(times>60)),
              peak=max(it['peak'] for it in items)/2**30,wire=size)
    path=codec_directory(name) / "assets.pt"
    data['assets']=path.stat().st_size
    if 'energy' in items[0]:
        e=np.sum([it['energy'] for it in items],axis=0)
        data['nmse']=(e[::2]/e[1::2].clip(1e-30)).tolist()
        parts=np.sum([it['parts'] for it in items],axis=0).tolist()
        data['parts']=parts+[size-sum(parts)]
    groups={}
    for i,r in enumerate(rows):groups.setdefault(r['task'],[]).append(i)
    rng=np.random.default_rng(185)
    draws=np.concatenate([rng.choice(g,(4000,len(g))) for g in groups.values()],1)
    refs=np.array([r['ref_score'] for r in rows]);pts=np.array([it['score'] for it in items])
    data['interval']=np.percentile(100*pts[draws].sum(1)/refs[draws].sum(1),[2.5,97.5]).tolist()
    strict=[r for r in rows if 4096<=r['cut']<=16384]
    data['strict_perf']=100*sum(r[name]['score'] for r in strict)/sum(r['ref_score'] for r in strict)
    return data
def get_arms(rows):
    return [k for k,v in rows[0].items() if isinstance(v,dict) and 'total_s' in v]
def frontier(stats):
    def dominates(a,b):
        x=[a['ratio'],-a['mean'],a['perf']];y=[b['ratio'],-b['mean'],b['perf']]
        return all(i>=j for i,j in zip(x,y)) and any(i>j for i,j in zip(x,y))
    return [k for k,s in stats.items() if not any(dominates(t,s) for t in stats.values())]
def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('jobs',nargs='+')
    ap.add_argument('--stage',default='dev')
    args=ap.parse_args()
    DEST.mkdir(exist_ok=True)
    stats={}
    lines=['# '+args.stage+' · 原版 LongBench-v1 延後提問','',
           '| 配置 | 壓縮率 | Performance | 分層 bootstrap 95% | 檢索 | 秒 平均 / P95 / 最大 | >60 秒 | 峰值 GiB | assets MiB |',
           '|---|---:|---:|---:|---:|---:|---:|---:|---:|']
    tasklines=[];samples=[];seen=None
    for job in args.jobs:
        rows=load(job)
        keys={(r['id'],r['cut'],r['ref_score']) for r in rows}
        assert seen is None or keys==seen
        seen=keys
        for name in get_arms(rows):
            d=summary(rows,name);stats[name]=d
            lo,hi=d['interval']
            lines.append(f"| {name} | {d['ratio']:.2f}× | {d['perf']:.2f}% | {lo:.2f}–{hi:.2f} | {d['retrieval']:.2f}/{d['retrieval_n']} | {d['mean']:.2f} / {d['p95']:.2f} / {d['worst']:.2f} | {d['timeouts']} | {d['peak']:.2f} | {d['assets']/2**20:.3f} |")
            for r in rows:
                it=r[name]
                samples.append(dict(arm=name,id=r['id'],task=r['task'],prefix=r['cut'],raw=r['raw'],bytes=it['bytes'],
                         score=it['score'],ref=r['ref_score'],total_s=it['total_s'],peak_bytes=it['peak'],prediction=it['prediction']))
            for task in sorted({r['task'] for r in rows}):
                subset=[r for r in rows if r['task']==task]
                tasklines.append(dict(arm=name,task=task,n=len(subset),points=sum(r[name]['score'] for r in subset),
                                      reference=sum(r['ref_score'] for r in subset)))
    for label,records in [('tasks',tasklines),('samples',samples)]:
        with (DEST/f'{args.stage}-{label}.csv').open('w') as f:
            writer=csv.DictWriter(f,fieldnames=list(records[0]));writer.writeheader();writer.writerows(records)
    lines+=['','三目標 Pareto（最大化實際壓縮率與 Performance、最小化 H200 平均全流程時間）：'+', '.join(frontier(stats)),
            '', '元件次序為位置差、精確首尾、K codes、V codes、K scales、V scales；背景字典另有共享索引與表，最後一欄均為 torch.save 開銷。NMSE 依 K、V、logit、attention output 排列。前三項對壓縮保留位置計算，背景字典以全位置計算；最後一項對完整 bf16 attention 輸出。診斷取每四層一層、該層全部 head、前綴末位置 query。', '']
    for name,d in stats.items():
        if 'parts' in d:lines.append(f"- {name} 實際 bytes {d['parts']}；NMSE {[round(x,5) for x in d['nmse']]}")
    lines+=['',f"作業 {', '.join(args.jobs)}。每筆 prediction、得分及耗時見 {args.stage}-samples.csv。"]
    (DEST/(args.stage+'.md')).write_text('\n'.join(lines)+'\n')
    (DEST/(args.stage+'.json')).write_text(json.dumps(stats,indent=2))
    print('\n'.join(lines[:len(stats)+4]))
if __name__=='__main__':main()
