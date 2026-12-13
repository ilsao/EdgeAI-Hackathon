"""Check seven H200 stress cases. Timing is evidence for this GPU only."""
import json
from pathlib import Path

def timing(paths,locks,cases):
    result={}
    for name,files in locks.items():
        if name=="v13_r180":
            continue
        found=[root/(name+"-stress.json") for root in paths if (root/(name+"-stress.json")).exists()]
        if len(found)!=1:
            raise ValueError(f"Expected one timing run for {name}")
        item=json.loads(found[0].read_text())
        rows=item["cases"]
        if item["locks"]!=files or item["name"]!=name or len(item["load_plus_init"])!=2:
            raise ValueError(f"Timing file mismatch for {name}")
        if [[r["n"],r["kind"],r["limit"]] for r in rows]!=cases:
            raise ValueError(f"Different cases for {name}")
        if not all(r["remap_identical"] and 0<r["size"]<=2*r["raw"] and 0<r["total"] for r in rows):
            raise ValueError(f"Restore, size or timing check failed for {name}")
        maximum=max(r["total"] for r in rows)
        startup=sum(item["load_plus_init"])
        result[name]=dict(job=item["job"],device=item["device"],n=len(rows),max_seconds=maximum,
                          initialization=startup,peak_gib=max(r["peak"] for r in rows)/2**30,
                          compression_max=max(r["compress"] for r in rows),
                          both_load_targets_identical=True,over60=sum(r["total"]>60 for r in rows),
                          thirty_at_slowest=maximum*30+startup,
                          scale_at_limit=(1800-startup)/30/maximum)
    return result

def run(task,model,tok):
    from dispatch import POOL
    from config import save
    from replay import CASES
    base=POOL/"results"
    result=timing([base/tag for tag in task["runs"]],task["locks"],CASES)
    save(base/task["tag"]/"summary.json",result)
    print(result)
