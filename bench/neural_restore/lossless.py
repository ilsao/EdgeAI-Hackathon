"""Identical input KV, equal reconstruction and full greedy answer across actual serialized wires."""
import io
import json
import os
import sys
from pathlib import Path
import torch

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent))
from common import prefill,load_model,tokenizer,WORK
from evaluate import codec,seconds
from razor_stack_masks import complete_masked
from prompt_audit import make_input
from eval_restore import documents,digest
from planes import OUT

@torch.inference_mode()
def main():
    stage=sys.argv[1]
    tmp=Path(os.environ["RESTORE_TMP"])
    if stage=="prepare":
        ids=json.loads((HERE/"pilot.json").read_text())
        selected=[ids[i] for i in (0,4,12)]
        rows,src=documents(selected)
        tok=tokenizer()
        cases=[make_input(tok,rows[k],src[k],"original_delayed") for k in selected]
        torch.save([torch.tensor(t[:cut]) for t,cut in cases],tmp/"prefix.pt")
        (tmp/"selected.json").write_text(json.dumps(selected))
        return
    model,tok=load_model(),tokenizer()
    names=["k10-b3-r16","k10-b3-r16-planes"]
    engines=[codec(OUT/a/"compress.py",1,model if stage=="encode" else None,tok if stage=="encode" else None) for a in names]
    if stage=="encode":
        for i,p in enumerate(torch.load(tmp/"prefix.pt",weights_only=True)):
            ids=p[None].cuda()
            _,kv,qs=prefill(model,ids,32)
            e=engines[0]
            mask=e.select_positions(e.importance(kv,qs,{"input_ids":ids}),True)
            extra=e.generate_restore(kv)
            stats=[]
            for j,eng in enumerate(engines):
                start=seconds();pack=(eng.pack_original(kv,mask),eng.pack_restore(extra));elapsed=seconds()-start
                out=tmp/f"{i}-{j}.pt"
                with out.open("wb") as f:torch.save(pack,f)
                stats.append({"bytes":out.stat().st_size,"packing_s":elapsed})
            (tmp/f"{i}.json").write_text(json.dumps(stats))
        return
    selected=json.loads((tmp/"selected.json").read_text())
    rows,src=documents(selected); results=[]
    for i,uid in enumerate(selected):
        ids,cut=make_input(tok,rows[uid],src[uid],"original_delayed")
        ids=torch.tensor([ids],device="cuda")
        stats=json.loads((tmp/f"{i}.json").read_text())
        baseline=None
        for j,eng in enumerate(engines):
            packet=torch.load(tmp/f"{i}-{j}.pt",weights_only=True)
            t=seconds(); layers=eng.decompress(packet); stats[j]["unpacking_s"]=seconds()-t
            signature=[[digest(x) for x in layer] for layer in layers]
            pred=complete_masked(model,tok,layers,ids,cut,rows[uid]["limit"])
            if j==0:baseline=(signature,pred)
            else:assert baseline==(signature,pred)
        results.append(dict(id=uid,cut=cut,fields=stats,kv_and_prediction_equal=True))
    (WORK/"neural_restore/lossless.json").write_text(json.dumps(results,indent=2)+"\n")
    print(results)
if __name__=="__main__":main()
