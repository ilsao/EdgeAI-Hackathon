"""Timed, isolated synthetic batches with the model passed to both constructors."""
from pathlib import Path
import os
import sys
import subprocess
from tempfile import TemporaryDirectory
from time import perf_counter

from config import FILES, read, save, sha
from dispatch import POOL

HERE = Path(__file__).resolve()
LENGTHS = (4096, 6145, 8193, 12288, 16384)
REQUESTS = (
    ("What station was visited on Day 5? Answer with the number only.", 32),
    ("List the first 100 days as a markdown table. Include all numeric fields and one row per day.", 512),
    ("Was Received positive on Day 3? Yes or No only.", 16),
    ("Give the first 16 days and amounts received, in chronological order.", 128),
    ("Which value is larger on Day 7, Stored or Shipped? Answer with one word.", 32),
    ("What was the received count on Day 25? Give a single number.", 32),
)


def cases(tok, mode):
    # Synthetic data only, deterministic regeneration in each interpreter.
    left, right = tok.apply_chat_template(
        [{"role":"user","content":"DATA"}], tokenize=False,
        add_generation_prompt=True, enable_thinking=False).split("DATA")
    encode = lambda s: tok.encode(s, add_special_tokens=False)
    prefix = encode(left)
    for j, (request, limit) in enumerate(REQUESTS):
        suffix = encode("\n\n"+request+right)
        for i,n in enumerate(LENGTHS):
            lines=[]
            for day in range(1300):
                station=(day*131+43*j+67*i)%1009
                count=(station*53+19+i)%309
                lines.append(f"Day {day} | Station {station} | Received {count} | Shipped {count//2} | Stored {count-count//2}\n")
            width=n-len(prefix)-(len(suffix) if mode=="complete" else 0)
            ids=prefix+encode("".join(lines))[:width]+suffix
            assert len(ids)==n if mode=="complete" else len(ids)>n
            yield n,ids,limit


def info(task):
    names=list(read(HERE.with_name("blind-lock.json")))
    assert task["parts"]==2*len(names)==8
    part=task["part"]
    name=names[part%len(names)]
    assert {f:sha(FILES/name/f) for f in ("compress.py","assets.pt")}==task["release"][name]
    return name,("delayed","complete")[part//len(names)]


def stage(task, phase, tmp):
    import torch
    from contextlib import ExitStack
    from common import load_model, prefill, tokenizer
    from continuation import complete_batched
    from profile_kv import module
    name,mode=info(task)
    torch.cuda.set_per_process_memory_fraction(min(1.,30*2**30/torch.cuda.get_device_properties(0).total_memory))
    def now():
        torch.cuda.synchronize()
        return perf_counter()
    start=now()
    model,tok=load_model(),tokenizer()
    cls=module(name).KVCompressor
    codec=cls(model,tok)
    init=now()-start
    stamps=[p._version for p in model.parameters()]
    def clean():
        assert stamps==[p._version for p in model.parameters()]
        assert all(not (m._forward_hooks or m._forward_pre_hooks) for m in model.modules())
    clean()
    def reject(*args):
        raise RuntimeError("Model call during reconstruction")
    results=[]
    with torch.inference_mode():
        for j,(n,seq,cap) in enumerate(cases(tok,mode)):
            path=tmp/f"{j}.pt"
            torch.cuda.reset_peak_memory_stats()
            if phase=="encode":
                x=torch.tensor([seq[:n]],device="cuda")
                begin=now()
                _,kv,q=prefill(model,x,codec.query_window)
                ready=now()
                packet=codec.compress(kv,q,dict(input_ids=x,context_length=n))
                encoded=now()
                with path.open("wb") as f:
                    torch.save(packet,f)
                end=now()
                size=path.stat().st_size
                assert 0<size<=2*147456*n
                row=dict(n=n,limit=cap,size=size,pre=ready-begin,compress=encoded-ready,dump=end-encoded)
                del packet,kv,q,x
            else:
                x=torch.tensor([seq],device="cuda")
                with ExitStack() as guard:
                    for m in model.modules():
                        guard.callback(m.register_forward_pre_hook(reject).remove)
                    begin=now()
                    with path.open("rb") as f:
                        packet=torch.load(f,weights_only=True,map_location="cpu")
                    loaded=now()
                    layers=codec.decompress(packet)
                    ready=now()
                assert len(layers)==36
                for k,v,mask in layers:
                    assert k.shape==v.shape==(1,8,n,128) and mask.shape==(1,8,n)
                    assert k.dtype==v.dtype==torch.bfloat16 and mask.dtype==torch.bool
                steps=[]
                with model.register_forward_hook(lambda *args: steps.append(1)):
                    start_decode=now()
                    cut=n
                    if mode=="complete":
                        layers=[tuple(v[:,:,:-1] for v in layer) for layer in layers]
                        cut-=1
                    complete_batched(model,tok,layers,x,cut,cap)
                    end=now()
                assert 1<=len(steps)<=cap
                row=dict(n=n,limit=cap,size=path.stat().st_size,load=loaded-begin,restore=ready-loaded,
                         decode=end-start_decode,steps=len(steps))
                del packet,layers,x,k,v,mask
            clean()
            row["peak"]=torch.cuda.max_memory_allocated()
            results.append(row)
            print(task["tag"],name,mode,phase,j+1,round(end-begin,3),flush=True)
    assert len(results)==30
    save(tmp/f"{phase}.json",dict(rows=results,init=init,source=sha(HERE),device=torch.cuda.get_device_name()))


def main(task):
    name,mode=info(task)
    out=POOL/"results"/task["tag"]
    with TemporaryDirectory(prefix="batch-",dir=os.environ["SCRATCH_EVAL"]) as tmp:
        tmp=Path(tmp)
        save(tmp/"task.json",task)
        start=perf_counter()
        for phase in ("encode","decode"):
            subprocess.run([sys.executable,"-B","-u",str(HERE),str(tmp),phase],check=True)
        seconds=perf_counter()-start
        a,b=[read(tmp/f"{s}.json") for s in ("encode","decode")]
    assert a["source"]==b["source"]==sha(HERE) and a["device"]==b["device"]
    rows=[]
    for x,y in zip(a["rows"],b["rows"],strict=True):
        assert all(x[k]==y[k] for k in ("n","size","limit"))
        row={**x,**y,"peak":max(x["peak"],y["peak"])}
        row["total"]=sum(row[k] for k in ("pre","compress","dump","load","restore","decode"))
        rows.append(row)
    assert len(rows)==30
    save(out/f'{task["part"]}.json',dict(job=os.environ["SLURM_JOB_ID"],part=task["part"],
        name=name,mode=mode,files=task["release"],device=a["device"],source=sha(HERE),
        rows=rows,wall=seconds,init=[a["init"],b["init"]]))
    if all((out/f"{i}.json").exists() for i in range(task["parts"])):
        try:
            (out/"summarizing").mkdir()
        except FileExistsError:
            return
        items=[]
        for i in range(8):
            path=out/f"{i}.json"
            data=read(path)
            assert data["files"]==task["release"] and data["part"]==i and data["source"]==sha(HERE)
            rows=data.pop("rows")
            assert len(rows)==30
            data.update(sha=sha(path),max_seconds=max(r["total"] for r in rows),
                        over60=sum(r["total"]>60 for r in rows),
                        peak_gib=max(r["peak"] for r in rows)/2**30,
                        total=sum(r["total"] for r in rows),steps512=sum(r["steps"]==512 for r in rows))
            items.append(data)
        save(out/"summary.json",dict(n=30,files=task["release"],runs=items))


if __name__=="__main__":
    assert __debug__
    tmp=Path(sys.argv[1])
    stage(read(tmp/"task.json"),sys.argv[2],tmp)
