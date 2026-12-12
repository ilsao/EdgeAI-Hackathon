"""LongBench-v1 with disjoint producer and decoder processes and matched historical controls."""
import hashlib
import json
import os
import sys
import zlib
from pathlib import Path

import numpy as np
import torch

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent))
from common import WORK,load_model,prefill,tokenizer
from evaluate import codec,score,seconds
from prompt_audit import make_input,complete
from compress import rows,restore,phase,rotate

OUT=WORK/"dckv_pilot"
FILES={"validation":"confirm-set.json","holdout":"audit-set.json"}
REF={"validation":"1013376","holdout":"1013212"}
ARMS=[(name,step) for name in ("j192","j128","j84","j64","j42","s16") for step in ("pca","kl64")]
ARMS += [("j64",step) for step in ("uniform","qat","kl16")]


def datasets(selected,tok):
    out={}
    samples={}
    refs={}
    for split in {r["split"] for r in selected}:
        samples.update({r["id"]:r for r in json.loads((WORK/"highrate_v1"/FILES[split]).read_text())})
        for i in range(16):
            items=json.loads((WORK/"highrate_v1"/REF[split]/f"{i}.json").read_text())
            refs.update({r["id"]:r for r in items})
    for s in selected:
        row=samples[s["id"]]
        with (WORK/"data"/(row["task"]+".jsonl")).open() as f:
            src=next(x for line in f if (x:=json.loads(line))["_id"]==row["id"])
        ids,cut=make_input(tok,row,src,"original_delayed")
        ref=refs[row["id"]]
        assert 4096<=cut<=len(ids)<=16384 and ref["cut"]==cut
        out[row["id"]]=(row,ids,cut,ref)
    return out


def digest(t):
    return hashlib.sha256(t.contiguous().cpu().view(torch.uint8).numpy().tobytes()).hexdigest()


def check_wire(engine,kv,packet,start=4):
    n,edge,blocks=packet
    stop=min(start+512,n-16)
    x=rows(kv,start,stop,engine.transform.joint)
    q,z=engine.transform.quantize(x)
    use,b=blocks[0]
    b=b.numpy().tobytes() if isinstance(b,torch.Tensor) else b
    u=np.frombuffer(zlib.decompress(b) if use else b,dtype=np.uint8)
    decoded=np.stack((u%16,u//16),axis=-1).reshape(-1)
    wanted=(q.transpose(1,2).contiguous().flatten().to(torch.uint8).cpu().numpy()%16)
    assert np.array_equal(decoded[:wanted.size],wanted)
    direct=restore(engine.transform.decode(z),engine.transform.joint,start)
    # Sample each tested layer for a cross-process comparison against the training computation.
    sample=direct[::4,:,::2,::17,::8].contiguous().cpu()
    co,si=phase(start,stop,x.device)
    k=kv[0][0][0,:,start:stop].float()
    rope_error=(rotate(rotate(k,co,-si),co,si)-k).abs().max().item()
    assert rope_error<.001
    return sample,rope_error


@torch.inference_mode()
def main():
    stage=sys.argv[1]
    shard=int(os.environ["SLURM_ARRAY_TASK_ID"])
    job=os.environ["SLURM_ARRAY_JOB_ID"]
    tmp=Path(os.environ["DCKV_TMP"])
    ids_file=tmp/"prefixes.pt"
    selected=json.loads((HERE/os.environ.get("DCKV_MANIFEST","pilot-ids.json")).read_text())[shard::8]
    tok=tokenizer()
    assets_root=OUT/os.environ.get("DCKV_WIRE","")
    arms=ARMS
    if os.getenv("DCKV_ARMS"):
        arms=[tuple(x.split("/")) for x in os.environ["DCKV_ARMS"].split(",")]
    if stage=="prepare":
        data=datasets(selected,tok)
        torch.save([(k,torch.tensor(ids[:cut])) for k,(_,ids,cut,_) in data.items()],ids_file)
        return
    torch.cuda.set_per_process_memory_fraction(min(1.,30*2**30/torch.cuda.get_device_properties(0).total_memory))
    model=load_model()
    if stage=="encode":
        data=torch.load(ids_file,weights_only=True)
        for i,(key,ids) in enumerate(data):
            ids=ids[None].cuda()
            torch.cuda.reset_peak_memory_stats()
            t=seconds()
            _,kv,qs=prefill(model,ids,window=32)
            pref=seconds()-t;peak=torch.cuda.max_memory_allocated()
            raw=sum(t.nbytes for layer in kv for t in layer)
            edges=torch.stack([torch.stack([torch.cat((t[0,:,:4],t[0,:,-16:]),1) for t in pair]) for pair in kv])
            meta=dict(pref_s=pref,raw=raw,edge_sha=digest(edges),cut=ids.size(1),arms={})
            del edges
            for name,step in arms:
                tag=f"{name}-{step}"
                folder=assets_root/name/step
                eng=codec(folder/"compress.py",1.,model,tok)
                torch.cuda.reset_peak_memory_stats()
                t=seconds()
                packet=eng.compress(kv,qs,{"input_ids":ids,"context_length":ids.size(1)})
                comp=seconds()-t
                file=tmp/f"{key}-{tag}.pt"
                t=seconds()
                with file.open("wb") as f:torch.save(packet,f)
                save=seconds()-t;alloc=torch.cuda.max_memory_allocated()
                size=file.stat().st_size
                assert size<=2*raw
                edge=packet[1].nbytes
                coded=sum(len(v) for _,v in packet[2])
                meta["arms"][tag]=dict(comp_s=comp,save_s=save,peak=max(peak,alloc),bytes=size,
                                       edge_bytes=edge,code_bytes=coded,metadata_bytes=size-edge-coded,
                                       assets_bytes=(folder/"assets.pt").stat().st_size)
                if i==0:
                    expected,rope=check_wire(eng,kv,packet)
                    torch.save(expected,tmp/f"{key}-{tag}.probe")
                    meta["arms"][tag]["rope_max_abs"]=rope
                del packet,eng
            (tmp/f"{key}.json").write_text(json.dumps(meta))
            del kv,qs
            print("encode",key,flush=True)
        return
    data=datasets(selected,tok)
    results=[]
    for i,record in enumerate(selected):
        key=record["id"]
        row,ids,cut,ref=data[key]
        ids=torch.tensor([ids],device="cuda")
        meta=json.loads((tmp/f"{key}.json").read_text())
        assert (cut,ref["raw"])==(meta["cut"],meta["raw"])
        meta.update(id=key,split=record["split"],task=row["task"],job=job,reference=ref["reference"],
                    ref_score=ref["ref_score"],plus3_fast={k:ref["plus3_fast"][k] for k in ("bytes","total_s","score","prediction","peak")})
        if i==0:
            _,full,_=prefill(model,ids[:,:cut],window=1)
            answer=complete(model,tok,full,ids,cut,row["limit"])
            assert answer==ref["reference"],(key,answer,ref["reference"])
            del full
        for name,step in arms:
            tag=f"{name}-{step}"
            eng=codec(assets_root/name/step/"compress.py",1.,None,None)
            file=tmp/f"{key}-{tag}.pt"
            torch.cuda.reset_peak_memory_stats()
            t=seconds()
            with file.open("rb") as f:packet=torch.load(f,map_location="cpu",weights_only=True)
            load=seconds()-t
            t=seconds();pairs=eng.decompress(packet);dec=seconds()-t
            alloc=torch.cuda.max_memory_allocated()
            assert len(pairs)==36 and all(k.dtype==v.dtype==torch.bfloat16 and k.shape==v.shape==(1,8,cut,128) for k,v in pairs)
            edges=torch.stack([torch.stack([torch.cat((t[0,:,:4],t[0,:,-16:]),1) for t in pair]) for pair in pairs])
            assert digest(edges)==meta["edge_sha"]
            del edges
            w=meta["arms"][tag]
            if i==0:
                expect=torch.load(tmp/f"{key}-{tag}.probe",weights_only=True)
                actual=torch.stack([torch.stack([t[0,::2,4:516:17,::8].cpu() for t in layer]) for layer in pairs[::4]])
                error=(actual.float()-expect.float()).abs()
                assert torch.allclose(actual,expect,rtol=.008,atol=.004),error.max()
                w["wire_max_abs"]=error.max().item()
            torch.cuda.reset_peak_memory_stats()
            t=seconds();answer=complete(model,tok,pairs,ids,cut,row["limit"]);gen=seconds()-t
            w.update(load_s=load,dec_s=dec,gen_s=gen,total_s=meta["pref_s"]+w["comp_s"]+w["save_s"]+load+dec+gen,
                     peak=max(w["peak"],alloc,torch.cuda.max_memory_allocated()),prediction=answer,score=score(row,answer))
            del packet,pairs,eng
            file.unlink()
        results.append(meta)
        print("decode",key,flush=True)
        folder=OUT/"eval"/job;folder.mkdir(parents=True,exist_ok=True)
        partial=folder/f"{shard}.partial"
        partial.write_text(json.dumps(results,ensure_ascii=False))
    partial.replace(folder/f"{shard}.json")

if __name__=="__main__":main()
