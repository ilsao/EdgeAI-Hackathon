"""Offline integrity check. No imports of model code, GPU packages or data loaders."""
from datetime import datetime
from pathlib import Path
import json
import re
from check_delivery import validate, sha, check

HERE=Path(__file__).resolve().parent
REQUIRED={"select8","accept","checkstandalone","verifyfiles","clockpass","textreport",
          "extval","legacy1","unseen","blindrep","auditrep","repaudit","repfull","certfull",
          "panels","overview","handoff","repseed","compatibility"}

def load(path):
    return json.loads(path.read_bytes())

def verify_bound(data):
    # Recheck the signed inequalities directly from the archived byte counts.
    for cohort in data["groups"].values():
        fields=cohort["fields"]
        check(fields[:2]==["raw","v13_r180"] and cohort["order"]==["delayed","complete"],"Anchor fields")
        rows=cohort["sizes"]
        check(len(rows)==cohort["n"]>=30 and all(len(r)==2 for r in rows),"Anchor set")
        for name,tests in cohort["certificates"].items():
            for key,cert in tests.items():
                if cert is None:
                    check(key=="bound","Missing target")
                    continue
                p,q,t=cert["numerator"],cert["denominator"],cert["rate_milli"]
                check(p>=0 and q>0 and t>0,"Invalid witness")
                def value(row):
                    x=1000*row[0]-180355*row[1]
                    y=1000*row[0]-t*row[fields.index(name)]
                    return p*x+q*y
                scores=sorted((max(map(value,r)) for r in rows),reverse=True)
                total=sum(scores[:30])
                check(total==cert["support"] and cert["impossible"]==(total<0),"Anchor inequality")
                check(t==387680 if key=="target" else total<0,"Invalid rate bound")


def audit(root,raw=None,partial=False):
    manifest=load(root/"index.json")
    locks=load(HERE/"blind-lock.json")
    check(sha(root/"ledger.json")==manifest["ledger"],"Ledger changed")
    ledger=load(root/"ledger.json")
    entries=manifest["results"]
    if not partial:
        check(REQUIRED<=entries.keys(),"Missing "+str(REQUIRED-entries.keys()))
    check(set(manifest["submissions"])==locks.keys(),"Submission list")
    files=validate(locks,HERE.parents[1]/"highrate/submissions")
    for name in locks:
        check(files[name]["files"]==manifest["submissions"][name],name+" release")
    verified=0
    shard_hashes=0
    for tag,entry in entries.items():
        check(re.fullmatch(r"[a-z0-9_]+",tag),tag)
        spec=load(root/tag/"run.json")
        check(spec["tag"]==tag and spec["kind"]==entry["kind"],tag+" descriptor")
        record=ledger["successful_tasks"][tag]
        check(sorted(row[0] for row in record["shards"])==list(range(spec["parts"])),tag+" incomplete")
        for label,digest in entry["artifacts"]:
            check(Path(label).name==label and re.fullmatch(r"[a-f0-9]{64}",digest),label)
            path=root/tag/label
            if path.stem.isdecimal() and spec.get("op")!="wire_check":
                shard_hashes+=1
                if raw is None:continue
                path=raw/tag/label
            check(path.is_file() and sha(path)==digest,f"{tag}/{label} mismatch")
            verified+=1
    for tag in ("accept","textreport","select8","extval","legacy1","certfull","repfull","overview"):
        if tag in entries:
            check(load(root/tag/"summary.json")["files"]==locks,tag+" candidate hashes")
    if not partial:
        check(sha(HERE/"blind-lock.json")==manifest["release_lock"]["sha256"],"Release lock")
        for rel,digest in manifest["scripts"].items():
            check(sha(HERE/rel)==digest,rel+" source changed")
        when=datetime.fromisoformat(manifest["release_lock"]["time"])
        for tag in ("extval","unseen"):
            check(all(datetime.fromisoformat(row[3])>when for row in ledger["successful_tasks"][tag]["shards"]),
                  tag+" before candidate lock")
        comparison=load(root/"compatibility/summary.json")
        check(len(comparison)==2,"Missing decoder comparison")
        expected_modes={"handoff":("certfull",156),"repseed":("repfull",600)}
        check({x["tag"] for x in comparison.values()}==set(expected_modes),"Decoder input")
        for entry in comparison.values():
            source=entry["tag"]
            reference,count=expected_modes[source]
            check(entry["reference"]==reference and entry["n"]==count,source+" comparison")
            check(entry["diagnostic_sha"]==sha(root/source/"summary.json"),source+" summary hash")
            check(entry["reference_sha"]==sha(root/reference/"summary.json"),source+" reference hash")
            check(0<=entry["baseline"]["same"]<=count,source+" BF16 coverage")
        if "batch30" in entries:
            test=load(root/"batch30/summary.json")
            check(test["n"]==30 and test["files"]==locks,"Timed batch")
            check(len(test["runs"])==8 and {(s["mode"],s["name"]) for s in test["runs"]}==
                  {(mode,name) for mode in ["complete","delayed"] for name in locks},"Batch coverage")
            for s in test["runs"]:
                check(s["source"]==manifest["scripts"]["batch30.py"] and s["files"]==locks,"Batch source")
                check(s["sha"]==dict(entries["batch30"]["artifacts"])[str(s["part"])+".json"],"Timed run")
                check(s["total"]>0 and s["wall"]>=s["total"] and s["max_seconds"]>0,"Timed duration")
        if "anchor" in entries:
            capacity=load(root/"anchor/summary.json")
            check(capacity["source"]==manifest["scripts"]["anchor.py"],"Anchor source")
            for tag,hashes in capacity["digests"].items():
                artifacts=dict(entries[tag]["artifacts"])
                check(hashes==[artifacts[f"{idx}.json"] for idx in range(16)],tag+" capacity inputs")
            verify_bound(capacity)
        if "keelguard" in entries:
            extra=load(root/"keelguard/summary.json")
            check(extra["lock"]==locks["asp_keel"] and extra["source"]==manifest["scripts"]["keel_margin.py"],"Guard identity")
            check(extra["n"]==len(extra["rows"])==40 and len(extra["shards"])==8,"Guard coverage")
            check(all(p["sha"]==dict(entries["keelguard"]["artifacts"])[str(p["part"])+".json"]
                      for p in extra["shards"]),"Guard inputs")
        overview=load(root/"overview/summary.json")
        check(len(overview["rows"])==40,"Missing overview rows")
        for tag,digest in overview["checksums"].items():
            check(sha(root/tag/"summary.json")==digest,tag+" overview input")
    return dict(runs=len(entries),artifacts_checked=verified,raw_shard_hashes=shard_hashes,
                raw_checked=raw is not None,submissions=list(files),partial=partial)

if __name__=="__main__":
    print(json.dumps(audit(HERE/"results"),indent=2))
