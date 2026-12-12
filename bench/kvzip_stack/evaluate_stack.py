"""Context-only producer, separate greedy consumer and matched wire-format auditing."""
import hashlib
import json
import os
import sys
from pathlib import Path

import numpy as np
import torch

HERE=Path(__file__).resolve().parent
BENCH=HERE.parent
ROOT=BENCH.parent
sys.path.insert(0,str(BENCH))
from common import WORK, load_model, tokenizer, prefill
from evaluate import codec, score, seconds
from prompt_audit import complete, make_input
from razor_stack_masks import complete_masked
sys.path.insert(0,str(BENCH/"highrate"))
from screen import article

OUT=WORK/"kvzip_stack"
HIST=WORK/"highrate_v1"
MODES=("deflate","zstd","field_zstd")
NUMERIC=("g1","g2_50","g2_30","g2_20")
REFS={"A":"1013034","B":"1013121","C":"1013212"}
FILES={"dev":WORK/"manifest.json","ablation":WORK/"manifest.json","A":HIST/"holdout.json",
       "B":HIST/"confirm-set.json","C":HIST/"audit-set.json","fresh":OUT/"fresh.json"}

def entries(stage):
    if stage=="smoke": return [*NUMERIC,"g3_old","g3_no_razor","g3_dense","g3_int4"]
    if stage=="dev":return NUMERIC
    if stage=="ablation":return ["g3_old","g3_no_razor","g3_dense","g3_int4"]
    return [json.loads((HERE/"results/frozen.json").read_text())["winner"],
            json.loads((HERE/"results/g1-frozen.json").read_text())["winner"]]

def modes(name,stage):
    if name.startswith("g3"):
        return ("deflate",)
    if stage in (*REFS,"fresh","stress"):
        return (*MODES,"deflate_joint")
    return MODES

def get_rows(stage,shard,tok):
    if stage in ("smoke","stress"):
        n=4608 if stage=="smoke" else 16384
        prefix=tok((article(401)+"\n")*8,return_tensors="pt").input_ids[0,:n].tolist()
        assert len(prefix)==n
        suffix=tok.encode("\nName one city mentioned in the records.",add_special_tokens=False)
        return [(dict(id=stage,task=stage,limit=8 if stage=="smoke" else 64),prefix+suffix,n)]
    rows=json.loads(FILES[stage].read_text())[shard::16]
    selected={r["id"] for r in rows}
    sources={}
    for task in {r["task"] for r in rows}:
        for line in (WORK/"data"/(task+".jsonl")).open():
            x=json.loads(line)
            if x["_id"] in selected:sources[x["_id"]]=x
    return [(r,*make_input(tok,r,sources[r["id"]],"original_delayed")) for r in rows]

def get_refs(stage,shard):
    if stage in ("dev","ablation"):
        path=WORK/"razor_stack/1012319/original_delayed"/f"{shard}.json"
    elif stage in REFS:
        path=HIST/REFS[stage]/f"{shard}.json"
    else:return {}
    return {r["id"]:r for r in json.loads(path.read_text())}

def digest(layout,fields):
    h=hashlib.sha256(repr(layout).encode())
    for key,value in fields.items():
        h.update(repr(key).encode())
        h.update(memoryview(value).cast("B"))
    return h.hexdigest()

def ledger(packet,mode):
    layout,data=packet
    if mode in ("zstd","deflate_joint"):return {"joint_frame":data[-1][-1].numel()}
    counts={}
    for (kind,field,width),cols in data.items():
        name=f"{'KV'[kind]}_field{field}"
        counts[name]=counts.get(name,0)+sum(c[-1].numel() for c in cols)
    return counts

def selection_stats(obj,n,rows,scores):
    counts=dict(active_heads=0,stored=0,visible=0,middle=0,free_topk_in_middle=0,ordinary_free_topk=0)
    for l,row in enumerate(rows):
        for h,(w,m) in enumerate(row):
            counts["stored"]+=w;counts["visible"]+=w+max(0,m-1)
            if m:counts["active_heads"]+=1;counts["middle"]+=m
            if obj.retrieval[l][h]:continue
            end=max(4,n-max(4000,n//5))
            budget=w+max(0,m-1) if obj.cfg["stage"]=="sequential" else w
            ix=obj.positions(scores[l,h],0,budget,min(8,n))
            counts["free_topk_in_middle"]+=int(((ix>=4)&(ix<end)).sum())
            counts["ordinary_free_topk"]+=len(ix)
    return counts

def hooks(model):
    return sum(len(m._forward_hooks)+len(m._forward_pre_hooks) for m in model.modules())

@torch.inference_mode()
def main():
    phase,stage=sys.argv[1:]
    shard=int(os.environ.get("SLURM_ARRAY_TASK_ID",0))
    execution_job=os.environ.get("SLURM_ARRAY_JOB_ID",os.environ["SLURM_JOB_ID"])
    job=os.environ.get("KVSTACK_RESULT_JOB",execution_job)
    scratch=Path(os.environ["AUDIT_TMP"])
    prefix_file=scratch/"prefixes.json"
    tok=tokenizer()
    if phase=="prepare":
        rows=get_rows(stage,shard,tok)
        prefix_file.write_text(json.dumps([dict(id=r["id"],ids=ids[:cut]) for r,ids,cut in rows]))
        return
    total=torch.cuda.get_device_properties(0).total_memory
    torch.cuda.set_per_process_memory_fraction(min(1.,30*2**30/total))
    model=load_model()
    arm_names=entries(stage)
    codecs={(n,m):codec(ROOT/"highrate/kvzip_stack"/n/m/"compress.py",1.,
                      model if phase=="encode" else None,tok if phase=="encode" else None)
            for n in arm_names for m in modes(n,stage)}
    rows = json.loads(prefix_file.read_text()) if phase=="encode" else get_rows(stage,shard,tok)
    refs = get_refs(stage,shard) if phase=="decode" else {}
    results=[]
    for row in rows:
        if phase=="encode":
            key=row["id"]
            ids=torch.tensor([row["ids"]],device="cuda")
            cut=ids.size(1)
            torch.cuda.reset_peak_memory_stats()
            start=seconds()
            _,kv,qs=prefill(model,ids,window=32)
            pref_s=seconds()-start
            pref_peak=torch.cuda.max_memory_allocated()
            raw=sum(t.nbytes for p in kv for t in p)
            rec=dict(id=key,cut=cut,raw=raw,pref_s=pref_s,job=job,execution_job=execution_job,arms={})
            scores={}
        else:
            qrow,ids,cut=row
            key=qrow["id"]
            ids=torch.tensor([ids],device="cuda")
            rec=json.loads((scratch/(key+".json")).read_text())
            assert cut==rec["cut"]
            rec["task"]=qrow["task"]
        for name in arm_names:
            obj=codecs[name,"deflate"]
            if phase=="encode":
                if obj.cfg["selector"] not in scores:
                    torch.cuda.reset_peak_memory_stats()
                    start=seconds()
                    before=hooks(model)
                    imp=obj.score(kv,qs,{"input_ids":ids,"context_length":cut})
                    scores[obj.cfg["selector"]]=(imp,seconds()-start,torch.cuda.max_memory_allocated())
                    assert hooks(model)==before
                imp,replay,score_peak=scores[obj.cfg["selector"]]
                torch.cuda.reset_peak_memory_stats()
                start=seconds()
                layout,fields=obj.raw(kv,qs,imp)
                base_s=seconds()-start
                base_peak=torch.cuda.max_memory_allocated()
                canonical=digest(layout,fields)
                rec["arms"][name]=dict(selection=selection_stats(obj,cut,layout[0][1],imp),
                                      checksum=canonical,replay_s=replay,numeric_s=base_s,wires={})
            canonical_kv=None
            for m in modes(name,stage):
                public_check = stage in ("smoke","stress")
                before = hooks(model) if public_check else None
                engine=codecs[name,m]
                wire=scratch/(key+"-"+name+"-"+m+".pt")
                item=rec["arms"][name]
                torch.cuda.reset_peak_memory_stats()
                start=seconds()
                if phase=="encode":
                    packet=(engine.compress(kv,qs,{"input_ids":ids,"context_length":cut})
                            if stage in ("smoke","stress") else engine.pack_fields(layout,fields))
                    with wire.open("wb") as f:torch.save(packet,f)
                    pack_s=seconds()-start
                    produce=pref_s+pack_s+(0 if stage in ("smoke","stress") else replay+base_s)
                    parts=ledger(packet,m);size=wire.stat().st_size
                    parts["archive_and_layout"]=size-sum(parts.values())
                    assert 0<=parts["archive_and_layout"] and size<=raw*2
                    item["wires"][m]=dict(bytes=size,parts=parts,produce_s=produce,
                                           peak=max(pref_peak,score_peak,base_peak,torch.cuda.max_memory_allocated()))
                else:
                    with wire.open("rb") as f:packet=torch.load(f,map_location="cpu",weights_only=True)
                    restored=engine.decompress(packet)
                    read_s=seconds()-start
                    decode_peak=torch.cuda.max_memory_allocated()
                    assert digest(*engine.unpack_fields(packet))==item["checksum"]
                    if m=="deflate":
                        # Keep reference on CPU while timing each mode with its own GPU cache.
                        canonical_kv=[[t.cpu() for t in layer] for layer in restored]
                        for layer in restored:
                            k,v=layer[:2]
                            assert k.dtype==v.dtype==torch.bfloat16 and k.shape==v.shape and k.shape[:2]==(1,8)
                            assert k.shape[-1]==128 and 0<k.size(2)<=cut
                            if stage in ("smoke","stress"):
                                assert k.isfinite().all() and v.isfinite().all()
                            if len(layer)==3:assert layer[2].dtype==torch.bool and layer[2].shape==k.shape[:3] and layer[2].any(-1).all()
                    else:
                        for a,b in zip(canonical_kv,restored,strict=True):
                            assert all(torch.equal(x,y.cpu()) for x,y in zip(a,b,strict=True))
                    torch.cuda.reset_peak_memory_stats()
                    start=seconds()
                    answer=complete_masked(model,tok,restored,ids,cut,qrow["limit"])
                    gen_s=seconds()-start
                    w=item["wires"][m]
                    w.update(total_s=w["produce_s"]+read_s+gen_s,read_s=read_s,gen_s=gen_s,
                             peak=max(w["peak"],decode_peak,torch.cuda.max_memory_allocated()),prediction=answer)
                    if stage not in ("smoke","stress"):w["score"]=score(qrow,answer)
                    assert answer==item["wires"]["deflate"]["prediction"]
                    del restored
                    wire.unlink()
                if public_check:
                    assert hooks(model)==before
                del packet
            if phase=="encode":del fields,layout
            else:del canonical_kv
        if phase=="encode":
            (scratch/(key+".json")).write_text(json.dumps(rec))
            del kv,qs,scores,imp
        else:
            if refs:
                old=refs[key]
                assert old["cut"]==cut and old["raw"]==rec["raw"]
                rec["ref_score"]=old["ref_score"]
            elif stage=="fresh":
                _,refkv,_=prefill(model,ids[:,:cut],window=1)
                answer=complete(model,tok,refkv,ids,cut,qrow["limit"])
                rec.update(reference=answer,ref_score=score(qrow,answer))
                del refkv
            results.append(rec)
        print(phase,stage,key,flush=True)
    if phase=="decode":
        directory=OUT/job
        directory.mkdir(parents=True,exist_ok=True)
        tmp=directory/f"{shard}.tmp"
        tmp.write_text(json.dumps(results,ensure_ascii=False))
        tmp.replace(directory/f"{shard}.json")

if __name__=="__main__":main()
