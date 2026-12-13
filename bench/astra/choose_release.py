"""Apply the recorded choice to audited 624-question totals, without holdout access."""
from dispatch import POOL
from config import read,save,sha
from pathlib import Path

def choose(report):
    assert report["mode"]=="delayed" and report["all"]["questions"]==624
    v=report["all"]["candidates"]
    base="v13_r180"
    safe="asp_keel"
    assert safe in v and base in v
    order=[n for n in v if n!=base]
    def quality(n):
        c=v[n]
        return c["pass95"] and c["within_0_2pp"] and c["within_0_2percent"]
    def key(n):
        return round(v[n]["ratio"],2),v[n]["performance"]
    passed=[n for n in order if quality(n)]
    primary=(max(passed,key=key) if passed
             else max(order,key=lambda n:v[n]["performance"]))
    faster=[n for n in order if v[n]["pass95"] and key(n)[0]>key(primary)[0] and not quality(n)]
    fast=max(faster,key=key,default=None)
    names=list(dict.fromkeys(n for n in [base,primary,fast,safe] if n))
    return dict(primary=primary,exploratory=fast,control=safe,passed=passed,
                names=names,files={n:report["files"][n] for n in names})

def run(task,model,tok):
    root=POOL/"results"
    source=root/task["source"]/"summary.json"
    policy=Path(__file__).with_name("decision.md")
    assert sha(policy)=="c8c0a8bd034c89f444c779242c1690578021c531654b08a1640d0eec7c9fc7bc"
    result=choose(read(source))
    result.update(dataset_sha=sha(source),policy_sha=sha(policy),source=sha(Path(__file__)))
    save(root/task["tag"]/"summary.json",result)
