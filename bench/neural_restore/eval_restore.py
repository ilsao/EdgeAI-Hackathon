"""Paired, delayed-question LongBench evaluation with isolated producer and consumer."""
import hashlib
import json
import os
import resource
import sys
from pathlib import Path

import torch

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent))
from common import ROOT,WORK,load_model,prefill,tokenizer
from evaluate import codec,score,seconds
from prompt_audit import make_input
from razor_stack_masks import complete_masked
import official

OUT=WORK/"neural_restore"
VAR=OUT/"variants"
BASE=ROOT/"highrate/submissions/conservative"
A="plus3_fast,k15-b16-r0,k10-b16-r0,k15-b16-r16,k10-b16-r16,official-k10-b16-r0,official-k10-b16-r16,k10-b3-r0,k10-b3-r16,k15-b3-r16"

def directory(arm):
    return BASE if arm=="plus3_fast" else VAR/arm.removeprefix("official-")

def rss():
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024

def groups():
    n=int(os.environ.get("N_SHARDS","8"))
    shard=int(os.environ["SLURM_ARRAY_TASK_ID"])
    ids=json.loads((HERE/os.environ.get("IDS","pilot.json")).read_text())
    return ids[shard::n]

def documents(wanted):
    manifest=os.environ.get("MANIFEST","manifest.json")
    rows={r["id"]:r for r in json.loads((WORK/manifest).read_text()) if r["id"] in wanted}
    src={}
    for task in {r["task"] for r in rows.values()}:
        for ln in (WORK/"data"/(task+".jsonl")).open():
            row=json.loads(ln)
            if row["_id"] in rows: src[row["_id"]]=row
    return rows,src

def digest(t):
    return hashlib.sha256(t.contiguous().cpu().view(torch.uint8).numpy().tobytes()).hexdigest()

def check_phase(eng,kv):
    # Compare real BF16 K with random query in native/contest coordinates in float32.
    from importlib import util
    spec=util.spec_from_file_location("phaseprobe",BASE/"compress.py")
    mod=util.module_from_spec(spec);spec.loader.exec_module(mod)
    k=kv[8][0][0,0,::127].float()
    q=torch.randn(1,128,device=k.device,generator=torch.Generator(device=k.device).manual_seed(92))
    rot=lambda x,p:mod.rotary(x,torch.tensor([p],device=k.device))
    delta=(rot(q,kv[0][0].size(2)+8)@k.T-rot(q,kv[0][0].size(2))@rot(k,-8).T).abs().max().item()
    assert delta < .05,delta
    return delta

@torch.inference_mode()
def main():
    stage=sys.argv[1]; ids=groups(); tmp=Path(os.environ["RESTORE_TMP"])
    shard=os.environ["SLURM_ARRAY_TASK_ID"];job=os.environ["SLURM_ARRAY_JOB_ID"]
    arms=os.environ.get("ARMS",A).split(",")
    if stage=="decode" and os.environ.get("IDS") in ("B.json","C.json"):
        import subprocess
        folder=OUT/"runs"/job
        folder.mkdir(exist_ok=True,parents=True)
        results=[]
        for index in range(len(ids)):
            subprocess.run([sys.executable,str(HERE/"sealed.py"),str(index)],check=True)
            results.append(json.loads((tmp/f"sealed-{index}.json").read_text()))
            (folder/f"{shard}.partial").write_text(json.dumps(results,ensure_ascii=False))
        (folder/f"{shard}.partial").replace(folder/f"{shard}.json")
        return
    tok=tokenizer()
    if stage=="prepare":
        rows,src=documents(ids)
        pref=[]
        for uid in ids:
            tokens,cut=make_input(tok,rows[uid],src[uid],"original_delayed")
            assert 4096<=cut<len(tokens)<=16384
            pref.append(torch.tensor(tokens[:cut]))
        torch.save(pref,tmp/"prefix.pt")
        return
    torch.cuda.set_per_process_memory_fraction(min(1,30*2**30/torch.cuda.get_device_properties(0).total_memory))
    with torch.inference_mode(False):
        model=load_model()
    if stage=="encode":
        engines={a:codec(directory(a)/"compress.py",1,model,tok) for a in arms}
        for index,prefix in enumerate(torch.load(tmp/"prefix.pt",weights_only=True)):
            prefix=prefix[None].cuda(); n=prefix.size(1)
            torch.cuda.reset_peak_memory_stats(); t=seconds()
            _,kv,qs=prefill(model,prefix,32)
            meta=dict(cut=n,raw=sum(x.nbytes for layer in kv for x in layer),pref_s=seconds()-t,
                      pref_peak=torch.cuda.max_memory_allocated(),arms={},prefix_sha=digest(prefix))
            imp={};extra=None
            for arm,e in engines.items():
                native=arm.startswith("official-"); rb=e.cfg.get("restore_bits",0)
                torch.cuda.reset_peak_memory_stats()
                if native not in imp:
                    t=seconds()
                    s=(official.evaluate(e,kv,prefix,OUT/"upstream/kvzip_press.py") if native else
                       e.importance(kv,qs,{"input_ids":prefix}))
                    imp[native]=s,seconds()-t,torch.cuda.max_memory_allocated()
                s,replay,sp=imp[native]
                if rb and extra is None:
                    t=seconds()
                    stamp=[p._version for p in model.parameters()]
                    synth=e.generate_restore(kv)
                    restore_s=seconds()-t
                    assert stamp==[p._version for p in model.parameters()]
                    assert not any(m._forward_hooks or m._forward_pre_hooks for m in model.modules())
                    extra=synth,restore_s,torch.cuda.max_memory_allocated()
                    assert torch.isfinite(synth).all() and synth.shape==(36,2,8,8,128)
                    meta["phase_error"]=check_phase(e,kv)
                t=seconds()
                om=official.choose(s,e.cfg["keep"],bool(rb)) if native else None
                if arm=="plus3_fast":
                    mask=e.choose(s);original=e.encode(kv,mask)
                else:
                    mask=e.select_positions(s.score_val[:,0] if native else s,bool(rb),om)
                    original=e.pack_original(kv,mask)
                packet=(original,e.pack_restore(extra[0])) if rb else original
                enc=seconds()-t+replay+(extra[1] if rb else 0)
                visible=int(mask.sum())+int(bool(rb))*8*288
                assert abs(visible-round(288*n*e.cfg["keep"]))<=1
                torch.cuda.synchronize();t=seconds()
                file=tmp/f"{index}-{arm}.pt"
                with file.open("wb") as f:torch.save(packet,f)
                save=seconds()-t
                w=dict(bytes=file.stat().st_size,enc_s=enc,replay_s=replay,synth_s=extra[1] if rb else 0,
                       save_s=save,visible=visible,peak=max(sp,torch.cuda.max_memory_allocated(),extra[2] if rb else 0,meta["pref_peak"]),
                       cpu_peak=rss(),restore_bytes=sum(x.nbytes for x in packet[1]) if rb else 0)
                assert w["bytes"]<=2*meta["raw"]
                meta["arms"][arm]=w
                del packet,original,mask
            (tmp/f"{index}.json").write_text(json.dumps(meta))
            del kv,qs,imp,s,extra
            print("encoded",index,n,flush=True)
        return
    rows,src=documents(ids)
    refdir=WORK/os.environ.get("REFERENCE","highrate_v1/1012881")
    refs={r["id"]:r for p in refdir.glob("*.json") for r in json.loads(p.read_text()) if r["id"] in ids}
    dest=OUT/"runs"/job;dest.mkdir(exist_ok=True,parents=True)
    engines={a:codec(directory(a)/"compress.py",1,None,None) for a in arms}
    results=[]
    for index,uid in enumerate(ids):
        row=rows[uid];tokens,cut=make_input(tok,row,src[uid],"original_delayed")
        tokens=torch.tensor([tokens],device="cuda");meta=json.loads((tmp/f"{index}.json").read_text())
        ref=refs[uid]
        assert meta["prefix_sha"]==digest(tokens[:,:cut]) and (meta["cut"],meta["raw"])==(cut,ref["raw"])
        meta.update(id=uid,task=row["task"],ref_score=ref["ref_score"],job=job)
        for arm,e in engines.items():
            file=tmp/f"{index}-{arm}.pt";w=meta["arms"][arm]
            torch.cuda.reset_peak_memory_stats()
            t=seconds()
            with file.open("rb") as f:packet=torch.load(f,weights_only=True,map_location="cpu")
            load=seconds()-t;t=seconds();layers=e.decompress(packet);dec=seconds()-t
            assert len(layers)==36 and all(p[0].dtype==p[1].dtype==torch.bfloat16 and p[0].shape==p[1].shape and p[0].size(2)<=cut for p in layers)
            assert w["visible"]==sum(int(p[2].sum()) if len(p)==3 else p[0].size(2)*8 for p in layers)
            t=seconds();pred=complete_masked(model,tok,layers,tokens,cut,row["limit"]);gen=seconds()-t
            w.update(load_s=load,dec_s=dec,gen_s=gen,score=score(row,pred),prediction=pred,
                     total_s=meta["pref_s"]+w["enc_s"]+w["save_s"]+load+dec+gen,
                     cpu_peak=max(w["cpu_peak"],rss()),peak=max(w["peak"],torch.cuda.max_memory_allocated()))
            if arm=="plus3_fast" and "plus3_15" in ref:
                w["historical_match"]=pred==ref["plus3_15"]["prediction"]
            del packet,layers
            file.unlink()
        results.append(meta)
        (dest/f"{shard}.partial").write_text(json.dumps(results,ensure_ascii=False))
        print("decoded",index,uid,flush=True)
    (dest/f"{shard}.partial").replace(dest/f"{shard}.json")

if __name__=="__main__": main()
