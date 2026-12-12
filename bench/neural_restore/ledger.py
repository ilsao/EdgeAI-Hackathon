"""Collect actual array-element GPU allocation from Slurm, including failed retries."""
import csv
import io
import json
import subprocess
import sys
from pathlib import Path

here=Path(__file__).resolve().parent
args=sys.argv[1:]
out=here/"results";out.mkdir(exist_ok=True)
cmd=["sacct","-X","-P","-n","-j",",".join(args),"-o","JobIDRaw,JobID,State,ElapsedRaw,AllocTRES,NodeList"]
data=subprocess.check_output(cmd,text=True)
rows=[]
for raw,job,state,elapsed,tres,nodes in csv.reader(io.StringIO(data),delimiter="|"):
    if "." in job or "[" in job: continue
    resources=dict(item.split("=",1) for item in tres.split(",") if "=" in item)
    gpus=int(resources.get("gres/gpu",0))
    assert gpus or not int(elapsed),(job,tres)
    rows.append(dict(job=job,state=state,seconds=int(elapsed),gpus=gpus,nodes=nodes,
                     gpu_seconds=gpus*int(elapsed),log=str(here.parents[1]/"logs/slurm"/("neural-"+job+".log"))))
(out/"slurm.json").write_text(json.dumps({"jobs":rows,"gpu_hours":sum(r["gpu_seconds"] for r in rows)/3600},indent=2)+"\n")
print(sum(r["gpu_seconds"] for r in rows)/3600)
