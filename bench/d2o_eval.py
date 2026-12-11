"""Compare new codecs with frozen delayed-question baselines without generating controls."""
import json
import os
import sys
from pathlib import Path

import torch

from common import WORK, load_model, prefill, tokenizer
from evaluate import score, seconds
from d2o_check import RATES, load
from prompt_audit import complete, make_input


@torch.inference_mode()
def main():
    phase = sys.argv[1]
    task = int(os.environ["SLURM_ARRAY_TASK_ID"])
    condition = ("original_delayed","delayed")[task//16]
    shard = task%16
    run_id = os.environ.get("D2O_RESULT_JOB", os.environ["SLURM_ARRAY_JOB_ID"])
    out = WORK/"d2o"/run_id/condition
    out.mkdir(parents=True,exist_ok=True)
    rows = json.loads((WORK/"manifest.json").read_text())[shard::16]
    history = WORK/"prompt-audit/1006220"/condition/f"{shard}.json"
    saved = {r["id"]:r for r in json.loads(history.read_text())}
    assert set(saved)=={r["id"] for r in rows}
    model, tok = load_model(),tokenizer()
    base = load("d2o_05")
    codecs = {f"{label}_{rate:02}": load(f"{label}_{rate:02}").KVCompressor(model,tok)
              for rate in RATES for label in ("d2o", "d2o_kitty")}
    sources = {}
    for taskname in {r["task"] for r in rows}:
        with (WORK/"data"/(taskname+".jsonl")).open() as stream:
            for line in stream:
                item = json.loads(line)
                if item["_id"] in saved:
                    sources[item["_id"]] = item
    scratch = Path(os.environ["AUDIT_TMP"])
    results = []
    for row in rows:
        key = row["id"]
        old = saved[key]
        tokens,cut = make_input(tok,row,sources[key],condition)
        ids = torch.tensor([tokens],device="cuda")
        assert (len(tokens),cut,row["task"])==(old["length"],old["cut"],old["task"])
        meta = scratch/(key+".json")
        if phase=="encode":
            ref = {"id":key,"task":row["task"],"cut":cut,"length":len(tokens),
                   "ref_score":old["ref_score"], "producer_job":os.environ["SLURM_ARRAY_JOB_ID"]}
            torch.cuda.reset_peak_memory_stats()
            start = seconds()
            _,kv,qs = prefill(model,ids[:,:cut],window=0)
            prefill_s = seconds()-start
            prefill_peak = torch.cuda.max_memory_allocated()
            ref["raw"] = sum(t.nbytes for pair in kv for t in pair)
            assert ref["raw"]==old["raw"]
            torch.cuda.reset_peak_memory_stats()
            start = seconds()
            scores, variances = base.attention_stats(kv,qs)
            stats_s = seconds()-start
            stats_peak = torch.cuda.max_memory_allocated()
            del qs
            for rate in RATES:
                torch.cuda.reset_peak_memory_stats()
                start = seconds()
                pairs = base.select_cache(kv,scores,variances,rate/100)
                select_s = seconds()-start
                lengths = [k.size(2) for k,v in pairs]
                assert sum(lengths)==round(len(kv)*cut*rate/100)
                select_peak = torch.cuda.max_memory_allocated()
                for label in ("d2o","d2o_kitty"):
                    name = f"{label}_{rate:02}"
                    torch.cuda.reset_peak_memory_stats()
                    start = seconds()
                    data = codecs[name].pack_selected(pairs)
                    enc = stats_s+select_s+seconds()-start
                    path = scratch/(key+"."+name)
                    torch.save(data,path)
                    nbytes = path.stat().st_size
                    assert nbytes <= 2*old["raw"]
                    ref[name] = dict(bytes=nbytes,enc=enc,lengths=lengths,
                                     encode_s=prefill_s+stats_s+select_s+seconds()-start,
                                     peak=max(prefill_peak,stats_peak,select_peak,torch.cuda.max_memory_allocated()))
                    del data
                del pairs
            del kv,scores
            meta.write_text(json.dumps(ref))
        else:
            ref = json.loads(meta.read_text())
            for name,obj in codecs.items():
                torch.cuda.reset_peak_memory_stats()
                start = seconds()
                path = scratch/(key+"."+name)
                packed = torch.load(path,weights_only=True,map_location="cpu")
                dec_start = seconds()
                pairs = obj.decompress(packed)
                dec_s = seconds()-dec_start
                lengths = ref[name]["lengths"]
                assert len(pairs)==36 and all(k.shape==v.shape==(1,8,n,128)
                                               for (k,v),n in zip(pairs,lengths,strict=True))
                pred = complete(model,tok,pairs,ids,cut,row["limit"])
                result = ref[name]
                result.update(total_s=result["encode_s"]+seconds()-start,
                              codec_s=result["enc"]+dec_s,
                              peak=max(result["peak"],torch.cuda.max_memory_allocated()),
                              score=score(row,pred),prediction=pred)
                del packed,pairs
                path.unlink()
            results.append(ref)
        print(condition,phase,key,flush=True)
    if phase=="decode":
        dest = out/f"{shard}.json"
        tmp = dest.with_suffix(".tmp")
        tmp.write_text(json.dumps(results,ensure_ascii=False))
        tmp.replace(dest)


if __name__ == "__main__":
    main()
