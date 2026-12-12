"""Validate all frozen benchmark rows and the research artifact import/size constraints."""
import ast
import csv
import hashlib
import json
import os
from pathlib import Path

HERE=Path(__file__).resolve().parent
WORK=Path(os.environ["KV_WORK"])
results=HERE/"results"
freeze=json.loads((HERE/"validation-freeze.json").read_text())
allowed={"torch","transformers","concurrent","contextlib","pathlib","zlib","numpy"}
checks={}
for name,r in freeze["assets"].items():
    directory=Path(r["path"])
    source=(directory/"compress.py").read_bytes()
    asset=(directory/"assets.pt").read_bytes()
    assert len(source)<2**20 and len(asset)<100*2**20
    for data,f in ((source,"compress.py"),(asset,"assets.pt")):
        assert hashlib.sha256(data).hexdigest()==r[f+"_sha256"]
    mod=ast.parse(source)
    modules=set()
    for node in ast.walk(mod):
        if isinstance(node,ast.Import):modules.update(a.name.split(".")[0] for a in node.names)
        if isinstance(node,ast.ImportFrom):
            assert node.level==0
            modules.add(node.module.split(".")[0])
        if isinstance(node,ast.Call) and isinstance(node.func,ast.Name):assert node.func.id not in ("__import__","exec","eval")
    assert not (modules-allowed)
    checks[name]=dict(imports=sorted(modules),utf8=True,source_bytes=len(source),assets_bytes=len(asset))
batches={}
for stage,job,control in (("development","1012881","plus3_15"),("B","1013376","plus3_fast"),("C","1013212","plus3_fast")):
    records={r["id"]:r for f in (WORK/"highrate_v1"/job).glob("*.json") for r in json.loads(f.read_text())}
    cur=[r for r in csv.DictReader((results/stage/"samples.csv").open()) if r["arm"]=="plus3_fast"]
    eq=0
    for row in cur:
        r=records[row["id"]]
        assert (int(row["cut"]),int(row["raw"]),float(row["ref"]))==(r["cut"],r["raw"],r["ref_score"])
        eq+=r[control]["prediction"]==row["prediction"]
    batches[stage]=dict(n=len(cur),exact_historical_predictions=eq,historical_control=control,job=job)
(results/"audit.json").write_text(json.dumps(dict(packages=checks,historical_baselines=batches),indent=2)+"\n")
print(batches)
