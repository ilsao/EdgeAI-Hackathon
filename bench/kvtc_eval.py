"""Compare new codecs with frozen delayed-question baselines without generating controls."""
import json
import os
import sys
from pathlib import Path
from time import perf_counter

import torch

from common import WORK, load_model, prefill, tokenizer
from evaluate import codec, score, seconds
from kvtc_check import ARMS, SUBMISSIONS
from prompt_audit import complete, make_input


@torch.inference_mode()
def main():
    phase = sys.argv[1]
    study = "papers" if "--papers" in sys.argv else "kvtc"
    arms = ("xkv","puzzlekv","razor","razor_kitty") if study=="papers" else ARMS
    if "--razor-mix" in sys.argv:
        study, arms = "razor_mixkvq", ("razor_mixkvq",)
    if "--razor-puzzle" in sys.argv:
        study, arms = "razor_puzzlekv", ("razor_puzzlekv",)
    if "--razor-factor" in sys.argv:
        from razor_factor_export import ARMS as factor_arms
        study, arms = "razor_factor", tuple(factor_arms)
    if "--razor-stack" in sys.argv:
        study, arms = "razor_stack", ("razor_refit", "razor_guarded", "razor_complement", "razor_complement_guarded")
    if "--guard-transforms" in sys.argv:
        study, arms = "guard_transforms", ("guard_align","guard_delta","guard_mini","guard_jolt")
    task = int(os.environ["SLURM_ARRAY_TASK_ID"])
    if study in ("razor_mixkvq", "razor_puzzlekv", "razor_factor", "razor_stack", "guard_transforms") and not 0 <= task < 16:
        raise ValueError("This study uses only the 16 original-template shards")
    condition = ("original_delayed","delayed")[task//16]
    shard = task%16
    run_id = os.environ.get(study.upper()+"_RESULT_JOB", os.environ["SLURM_ARRAY_JOB_ID"])
    out = WORK/study/run_id/condition
    out.mkdir(parents=True,exist_ok=True)
    rows = json.loads((WORK/"manifest.json").read_text())[shard::16]
    history = WORK/"prompt-audit/1006220"/condition/f"{shard}.json"
    saved = {r["id"]:r for r in json.loads(history.read_text())}
    assert set(saved)=={r["id"] for r in rows}
    model, tok = load_model(),tokenizer()
    codecs = {a:codec(SUBMISSIONS/a/"compress.py",1,model,tok) for a in arms}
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
            _,kv,qs = prefill(model,ids[:,:cut],window=1 if study in ("papers","razor_puzzlekv") else 32)
            prefill_s = seconds()-start
            prefill_peak = torch.cuda.max_memory_allocated()
            ref["raw"] = sum(t.nbytes for pair in kv for t in pair)
            assert ref["raw"]==old["raw"]
            for name,obj in codecs.items():
                torch.cuda.reset_peak_memory_stats()
                start = seconds()
                data = obj.compress(kv,qs,{"input_ids":ids[:,:cut],"context_length":cut})
                enc = seconds()-start
                path = scratch/(key+"."+name)
                torch.save(data,path)
                nbytes = path.stat().st_size
                assert nbytes <= 2*old["raw"]
                ref[name] = dict(bytes=nbytes,enc=enc,encode_s=prefill_s+seconds()-start,
                                 peak=max(prefill_peak,torch.cuda.max_memory_allocated()))
                del data
            del kv, qs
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
                lengths = obj.budgets(cut, 36) if study in ("razor_factor", "razor_stack", "guard_transforms") else [cut]*36
                assert len(pairs) == 36 and all(layer[0].shape == layer[1].shape == (1,8,n,128)
                    for layer, n in zip(pairs, lengths, strict=True))
                if any(len(layer) == 3 for layer in pairs):
                    from razor_stack_masks import complete_masked
                    pred = complete_masked(model,tok,pairs,ids,cut,row["limit"])
                else:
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
