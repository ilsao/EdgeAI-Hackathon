"""Freeze the remaining development cases and two pre-existing validation batches by ID/length."""
import json
import os
from pathlib import Path

here=Path(__file__).resolve().parent
work=Path(os.environ["KV_WORK"])
pilot=set(json.loads((here/"pilot.json").read_text()))
for name,manifest,job in (("development","manifest.json","1012881"),
                          ("B","highrate_v1/confirm-set.json","1013376"),
                          ("C","highrate_v1/audit-set.json","1013212")):
    rows=json.loads((work/manifest).read_text())
    cuts={r["id"]:r["cut"] for p in (work/"highrate_v1"/job).glob("*.json") for r in json.loads(p.read_text())}
    ids=[r["id"] for r in rows if 4096<=cuts[r["id"]]<=r["length"]<=16384]
    (here/(name+".json")).write_text(json.dumps(ids,indent=2)+"\n")
    if name=="development":
        assert pilot.issubset(ids)
        (here/"remaining.json").write_text(json.dumps([uid for uid in ids if uid not in pilot],indent=2)+"\n")
    print(name,len(ids))
