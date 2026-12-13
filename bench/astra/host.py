"""Single-GPU Slurm resident worker for local experiments. No shell in work items."""
import gc
import importlib
import json
import os
from pathlib import Path
import subprocess
import sys
import time
import traceback

from dispatch import POOL as pool
rank = int(os.environ["SLURM_ARRAY_TASK_ID"])
job = os.environ["SLURM_JOB_ID"]
end = min(int(os.environ["ASTRA_FINISH"]), int(os.environ.get("SLURM_JOB_END_TIME",time.time()+14400))-25)
assert pool.stat().st_uid == os.getuid() and not pool.stat().st_mode & 0o077
assert os.environ['SLURM_JOB_PARTITION']=='h200_256gpu'
for d in ("queued","active","done","beats","results","fail"):
    (pool/d).mkdir(exist_ok=True)
from config import save
import torch
from common import load_model, tokenizer

def report(state, name=""):
    save(pool/"beats"/f"{rank}.json",dict(time=time.time(),state=state,name=name,rank=rank,job=job,host=os.uname().nodename,end=end))

def claim():
    for path in sorted((pool/"queued").glob("*.json")):
        try:
            obj=json.loads(path.read_bytes())
            if rank not in obj['ranks']:
                continue
            dest=pool/"active"/path.name
            path.rename(dest)
            return dest,obj
        except FileNotFoundError:
            pass
    return None,None

def clean(model):
    assert all(not (m._forward_hooks or m._forward_pre_hooks) for m in model.modules())
    return [w._version for w in model.parameters()]

def main():
    report("start")
    print("CUDA",torch.cuda.get_device_name(),torch.cuda.mem_get_info(),"until",end)
    torch.cuda.set_per_process_memory_fraction(min(1., 30*2**30/torch.cuda.get_device_properties(0).total_memory))
    model,tok=load_model(),tokenizer()
    stamp=clean(model)
    print("Ready",time.ctime())
    current=0
    while time.time()<end and not (pool/"STOP").exists():
        path,task=claim()
        if path is None:
            if time.time()-current>10:
                report("idle")
                current=time.time()
            time.sleep(0.8)
            continue
        name=path.stem
        kind=task["kind"]
        start=time.time()
        report("run",name)
        print("BEGIN",time.ctime(),name)
        try:
            if kind in ("formal","stress","verify","train","audit"):
                model=None
                gc.collect()
                torch.cuda.empty_cache()
                phases={"formal":["encode","decode","grade"],"stress":["encode","decode"]}.get(kind,["run"])
                for phase in phases:
                    subprocess.run([sys.executable,"-u",str(Path(__file__).with_name(kind+".py")),str(path),phase],check=True,timeout=max(1,end-time.time()))
            else:
                assert kind in ("screen","stats","profile_kv","probe","teacher","study","summary","events")
                if model is None:
                    model=load_model()
                    stamp=clean(model)
                mod=importlib.reload(importlib.import_module(kind))
                mod.run(task,model,tok)
                assert clean(model)==stamp
            outcome="done"
        except Exception:
            traceback.print_exc()
            outcome="fail"
            model=None
        gc.collect()
        torch.cuda.empty_cache()
        task.update(rank=rank,job=job,start=start,elapsed=time.time()-start)
        save(path,task)
        path.rename(pool/outcome/path.name)
        report("idle")
        print(outcome,name,round(time.time()-start,2))
    report("closed")

if __name__=='__main__':
    main()
