"""Two-process article-only LongBench evaluation. Share replay measurements across matched arms."""
import json,os,sys
from pathlib import Path
from paths import codec_directory
import torch
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from common import WORK,load_model,tokenizer,prefill
from evaluate import codec,score,seconds
from prompt_audit import make_input,complete
from razor_stack_masks import complete_masked
from screen import metrics

OUT=WORK/'highrate_v1'
@torch.inference_mode()
def main():
    phase,run=sys.argv[1:]
    cfg=json.loads((OUT/(run+'.json')).read_text())
    shard=int(os.environ['SLURM_ARRAY_TASK_ID'])
    job=os.environ['SLURM_ARRAY_JOB_ID']
    stage=cfg['stage']
    scratch=Path(os.environ['AUDIT_TMP'])
    prefix_file=scratch/'prefixes.json'
    if stage=='holdout' and phase=='encode':
        # This process opens only prefix IDs. No questions, labels, or reference answers.
        rows=json.loads(prefix_file.read_text())
    else:
        rows=json.loads((OUT/cfg.get('manifest','holdout.json') if stage=='holdout' else WORK/'manifest.json').read_text())[shard::16]
        sources={}
        wanted={r['id'] for r in rows}
        for task in {r['task'] for r in rows}:
            for ln in (WORK/'data'/(task+'.jsonl')).open():
                x=json.loads(ln)
                if x['_id'] in wanted:sources[x['_id']]=x
    tok=tokenizer()
    if phase=='prepare':
        prefixes=[]
        for row in rows:
            ids,cut=make_input(tok,row,sources[row['id']],'original_delayed')
            prefixes.append(dict(id=row['id'],task=row['task'],ids=ids[:cut]))
        prefix_file.write_text(json.dumps(prefixes))
        return
    if stage=='holdout':
        total=torch.cuda.get_device_properties(0).total_memory
        torch.cuda.set_per_process_memory_fraction(min(1.,30*2**30/total))
    else:
        history={r['id']:r for r in json.loads((WORK/'razor_stack/1012319/original_delayed'/f'{shard}.json').read_text())}
    references={}
    if phase=='decode' and 'reference_job' in cfg:
        ref_file=OUT/cfg['reference_job']/f'{shard}.json'
        references={r['id']:r for r in json.loads(ref_file.read_text())}
    model=load_model()
    run_id=os.environ.get("HIGHRATE_RESULT_JOB",job)
    dest=OUT/run_id
    dest.mkdir(exist_ok=True)
    results=[]
    for row in rows:
        key=row['id']
        if stage=='holdout' and phase=='encode':
            ids=row['ids'];cut=len(ids)
        else:
            ids,cut=make_input(tok,row,sources[key],'original_delayed')
        ids=torch.tensor([ids],device='cuda')
        path=scratch/(key+'.json')
        if phase=='encode':
            torch.cuda.reset_peak_memory_stats()
            start=seconds()
            _,kv,qs=prefill(model,ids[:,:cut],window=32)
            pref=seconds()-start
            prefpeak=torch.cuda.max_memory_allocated()
            raw=sum(t.nbytes for p in kv for t in p)
            r=dict(id=key,task=row['task'],raw=raw,cut=cut,job=run_id,producer_job=job)
            if stage!='holdout':
                assert cut==history[key]['cut'] and raw==history[key]['raw']
                r['ref_score']=history[key]['ref_score']
            previous={}
        else:
            r=json.loads(path.read_text())
        for name in cfg['arms']:
            directory=codec_directory(name)
            obj=codec(directory/'compress.py',1.,model,tok)
            wire=scratch/(key+'.'+name)
            torch.cuda.reset_peak_memory_stats()
            if phase=='encode':
                if name=='razor_guarded':
                    start=seconds()
                    packet=obj.compress(kv,qs,{'input_ids':ids[:,:cut],'context_length':cut})
                    timing=seconds()-start
                    item={}
                else:
                    mode=obj.cfg['select']
                    if obj.cfg['keep']==1: mode='all'
                    if mode not in previous:
                        start=seconds()
                        imp=(obj.importance(kv,qs,{'input_ids':ids[:,:cut]}) if mode!='all' else
                             torch.ones(len(kv),8,cut,device='cuda'))
                        previous[mode]=(imp,seconds()-start,torch.cuda.max_memory_allocated())
                    imp,replay,scorepeak=previous[mode]
                    start=seconds()
                    mask=obj.choose(imp)
                    packet=obj.encode(kv,mask,qs) if obj.cfg.get("rd") else obj.encode(kv,mask)
                    timing=replay+seconds()-start
                    bg=obj.cfg.get('background',0)
                    primary=packet[0] if bg else packet
                    parts=obj.breakdown(packet) if obj.cfg.get("rd") else [sum(len(layer[i]) for layer in primary[2]) for i in range(6)]
                    if bg:
                        parts.extend([len(packet[1]),sum(len(v) for t in packet[2] for v in t)])
                    item=dict(replay_s=replay,parts=parts,
                              kept=int(mask.sum()),scorepeak=scorepeak)
                start=seconds()
                torch.save(packet,wire)
                saved=seconds()-start
                item.update(bytes=wire.stat().st_size,enc_s=timing,produce_s=pref+timing+saved,
                            peak=max(prefpeak,item.get('scorepeak',0),torch.cuda.max_memory_allocated()))
                assert item['bytes']<=raw*2
                if name!='razor_guarded':
                    rec=obj.decompress(packet)
                    item['energy']=metrics(kv,rec,torch.ones_like(mask) if bg else mask,[q[:,:,-1:] for q in qs])
                    del rec
                r[name]=item
                del packet
            else:
                start=seconds()
                packet=torch.load(wire,map_location='cpu',weights_only=True)
                restored=obj.decompress(packet)
                assert len(restored)==36 and all(l[0].shape==l[1].shape and 0<l[0].size(2)<=cut for l in restored)
                pred=complete_masked(model,tok,restored,ids,cut,row['limit'])
                it=r[name]
                it.update(total_s=it['produce_s']+seconds()-start,peak=max(it['peak'],torch.cuda.max_memory_allocated()),
                          score=score(row,pred),prediction=pred,decode_reserved=torch.cuda.max_memory_reserved())
                del packet,restored
                wire.unlink()
            del obj
        if phase=='encode':
            previous.clear()
            del kv,qs
            path.write_text(json.dumps(r))
        else:
            if references:
                ref=references[key]
                assert ref['raw']==r['raw'] and ref['cut']==cut
                r.update(reference=ref['reference'],ref_score=ref['ref_score'])
            elif stage=='holdout':
                _,full_kv,_=prefill(model,ids[:,:cut],window=1)
                reference=complete(model,tok,full_kv,ids,cut,row['limit'])
                r.update(reference=reference,ref_score=score(row,reference))
                del full_kv
            results.append(r)
        print(phase,key,flush=True)
    if phase=='decode':
        tmp=dest/f'{shard}.tmp'
        tmp.write_text(json.dumps(results,ensure_ascii=False))
        tmp.replace(dest/f'{shard}.json')
if __name__=='__main__':main()
