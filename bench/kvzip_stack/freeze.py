"""Select using unrounded development points and portable bytes only."""
import hashlib
import json
import os
import sys
from pathlib import Path
from shutil import copyfile

from build import HERE,OUT,build,build_single_deflate

def read_job(job):
    folder=Path(os.environ["KV_WORK"])/"kvzip_stack"/job
    rows=[r for i in range(16) for r in json.loads((folder/f"{i}.json").read_text())]
    assert len(rows)==len({r["id"] for r in rows})==100 and all(r["job"]==job for r in rows)
    return rows

def main():
    job=sys.argv[1]
    rows=read_job(job)
    data={}
    for arm in ("g2_20","g2_30","g2_50"):
        items=[r["arms"][arm]["wires"]["deflate"] for r in rows]
        data[arm]=dict(ratio=sum(r["raw"] for r in rows)/sum(x["bytes"] for x in items),
                       perf=100*sum(x["score"] for x in items)/sum(r["ref_score"] for r in rows),
                       worst=max(x["total_s"] for x in items))
    for threshold in (98,95):
        eligible=[n for n,d in data.items() if d["perf"]>=threshold and d["worst"]<60]
        if eligible:
            winner=max(eligible,key=lambda n:data[n]["ratio"])
            rule=f"Performance >= {threshold} and maximum <60 s; highest measured ratio"
            break
    else:
        winner=max(data,key=lambda n:(data[n]["perf"],data[n]["ratio"]))
        rule="exploratory: highest Performance"
    build(winner,only_ablation=True)
    build_single_deflate(winner)
    candidates={}
    for mode in ("deflate","deflate_joint","field_zstd","zstd"):
        role={"deflate":"portable","deflate_joint":"portable_single_deflate","field_zstd":"research_field_zstd","zstd":"research_zstd"}[mode]
        dest=OUT/"frozen"/role
        dest.mkdir(parents=True,exist_ok=True)
        candidates[role]={}
        for file in ("assets.pt","compress.py"):
            copyfile(OUT/winner/mode/file,dest/file)
            candidates[role][file]=hashlib.sha256((dest/file).read_bytes()).hexdigest()
    rec=dict(winner=winner,development_job=job,rule=rule,development=data,files=candidates)
    (HERE/"results/frozen.json").write_text(json.dumps(rec,indent=2))
    print(json.dumps(rec,indent=2))
if __name__=="__main__":main()
