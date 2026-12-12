"""A fresh decoder for one article. All arms restore before any question or label file is opened."""
import json
import os
import sys
from pathlib import Path
import torch

from eval_restore import OUT,WORK,groups,directory,rss,seconds,codec,documents,digest
from common import load_model,tokenizer
from prompt_audit import make_input
from evaluate import score
from razor_stack_masks import complete_masked

@torch.inference_mode()
def consume(index):
    tmp=Path(os.environ["RESTORE_TMP"])
    meta=json.loads((tmp/f"{index}.json").read_text())
    arms=os.environ["ARMS"].split(",")
    device=torch.cuda.get_device_properties(0)
    torch.cuda.set_per_process_memory_fraction(min(1.,30*2**30/device.total_memory))
    tok=tokenizer()
    with torch.inference_mode(False):model=load_model()
    cut=meta["cut"]
    waiting={}
    for arm in arms:
        eng=codec(directory(arm)/"compress.py",1.,None,None)
        path=tmp/f"{index}-{arm}.pt"
        torch.cuda.reset_peak_memory_stats(); t=seconds()
        with path.open("rb") as f:packet=torch.load(f,weights_only=True,map_location="cpu")
        load=seconds()-t;t=seconds(); layers=eng.decompress(packet);dec=seconds()-t
        assert len(layers)==36 and all(p[0].dtype==p[1].dtype==torch.bfloat16 and
             p[0].shape==p[1].shape and p[0].size(2)<=cut for p in layers)
        w=meta["arms"][arm]
        assert w["visible"]==sum(int(p[2].sum()) if len(p)==3 else p[0].size(2)*8 for p in layers)
        waiting[arm]=[tuple(t.cpu() for t in layer) for layer in layers]
        w.update(load_s=load,dec_s=dec,peak=max(w["peak"],torch.cuda.max_memory_allocated()),
                 cpu_peak=max(w["cpu_peak"],rss()))
        del layers,packet,eng
        path.unlink()
    # The first question/manifest read in this process is below. Only CPU copies
    # of the BF16 evaluator input are staged to keep the 30 GiB GPU cap.
    uid=groups()[index]
    rows,src=documents([uid])
    row=rows[uid];tokens,new_cut=make_input(tok,row,src[uid],"original_delayed")
    tokens=torch.tensor([tokens],device="cuda")
    shard=int(os.environ["SLURM_ARRAY_TASK_ID"])
    refdir=WORK/os.environ["REFERENCE"]
    # Subset ordering may differ from the reference shard.
    ref=next(r for f in refdir.glob("*.json") for r in json.loads(f.read_text()) if r["id"]==uid)
    assert meta["prefix_sha"]==digest(tokens[:,:cut]) and (cut,meta["raw"])==(new_cut,ref["raw"])
    meta.update(id=uid,task=row["task"],job=os.environ["SLURM_ARRAY_JOB_ID"],ref_score=ref["ref_score"],
                sealed=True)
    for arm in arms:
        torch.cuda.reset_peak_memory_stats()
        layers=[tuple(t.cuda() for t in p) for p in waiting.pop(arm)]
        t=seconds();pred=complete_masked(model,tok,layers,tokens,cut,row["limit"]);gen=seconds()-t
        w=meta["arms"][arm]
        w.update(gen_s=gen,score=score(row,pred),prediction=pred,
                 total_s=meta["pref_s"]+w["enc_s"]+w["save_s"]+w["load_s"]+w["dec_s"]+gen,
                 cpu_peak=max(w["cpu_peak"],rss()),peak=max(w["peak"],torch.cuda.max_memory_allocated()))
        if arm=="plus3_fast" and "plus3_fast" in ref:w["historical_match"]=pred==ref[arm]["prediction"]
        del layers
    (tmp/f"sealed-{index}.json").write_text(json.dumps(meta,ensure_ascii=False))
    print("sealed decode",index,uid,flush=True)
if __name__=="__main__":consume(int(sys.argv[1]))
