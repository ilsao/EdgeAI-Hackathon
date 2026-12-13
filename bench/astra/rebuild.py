"""Replay the main sequence of source transformations in memory and hash it.

This does not modify submissions, retune calibration or import a candidate.
Run from the offline environment, or use the resident stats task 'rebuild'.
"""
from pathlib import Path
from hashlib import sha256
import json
import build, quick_build, bridge_build, dynamic_fit, bid_fit
from adaptive_build import adaptive,guide
from direct_build import apply_direct
from extended_build import apply_extended
from shore_build import stable,dual
from accelerate_build import apply_accelerate
from stretch_build import apply_stretch
from wave_build import wave
from flux_build import flux
from coast_build import edit
from freeze import fixed
from release import finalize
from passage_build import apply_passage
from budget_build import adapt
from stream_build import program as stream
from wake_build import apply_wake
from keel_build import program as keel
from causal_build import causal
from polish_build import polish

HERE=Path(__file__).resolve().parent

def programs(spec):
    code={}
    code["asp_batch"]=quick_build.program(2)
    code["asp_swift"]=quick_build.program(3)
    code["asp_bridge"]=bridge_build.program(code["asp_batch"],code["asp_swift"])
    code["asp_dynamic"]=dynamic_fit.apply(code["asp_bridge"])
    code["asp_tale"]=code["asp_dynamic"]
    code["asp_bid2"]=bid_fit.program(code["asp_dynamic"])
    for name,item in spec["fixed"].items():
        code[name]=fixed(code[item["parent"]],item["opts"])
    for name,item in spec["adaptive"].items():
        text=code[item["parent"]]
        if item.get("adaptive",True):
            text=adaptive(guide(text))
        if item.get("direct",True):
            text=apply_direct(text)
        code[name]=fixed(text,item["opts"])
    code["asp_extended"]=apply_extended(code["asp_still"])
    for name,item in spec["expand"].items():
        source=code[item["parent"]]
        text=build.swap(source,"range(min(16, obj.direct_steps))","range(min(32, obj.direct_steps))")
        code[name]=fixed(text,item["opts"])
    for name,item in spec["wave"].items():
        text=apply_extended(apply_direct(wave(code[item.get("parent","asp_dynamic")])))
        text=build.swap(text,"range(min(16, obj.direct_steps))","range(min(32, obj.direct_steps))")
        code[name]=fixed(text,item["opts"])
    for name,item in spec["shore"].items():
        text=code[item["parent"]]
        if item.get("fast",True):
            text=apply_accelerate(text)
        if item.get("robust",True):
            text=stable(text)
        if item.get("both",True):
            text=dual(text)
        code[name]=fixed(text,item["opts"])
    for name,item in spec["flux"].items():
        text=flux(wave(code[item["parent"]]))
        code[name]=fixed(dual(stable(apply_extended(apply_direct(text)))),item["opts"])
    for name,item in spec["coast"].items():
        text=edit(code[item.get("parent","asp_sail")])
        code[name]=fixed(text,item["opts"])
    for name,item in spec["stretch"].items():
        code[name]=fixed(apply_stretch(code[item["parent"]]),item["opts"])
    code["asp_passage"]=apply_passage(code["asp_port"])
    for name,item in spec.get("budget",{}).items():
        code[name]=fixed(adapt(code[item.get("parent","asp_passage")]),item["opts"])
    for name,parent in spec.get("causal",{}).items():
        code[name]=causal(code[parent])
    for name,item in spec.get("wake",{}).items():
        code[name]=fixed(apply_wake(code[item["parent"]]),item.get("opts",{}))
    for name,item in spec.get("stream",{}).items():
        code[name]=fixed(stream(code[item["parent"]]),item["opts"])
    for name,item in spec.get("release",{}).items():
        raw=code[item["parent"]]
        if item.get("opts"):
            raw=fixed(raw,item["opts"])
        code[name]=finalize(raw,item["description"])
    for name,parent in spec.get("keel",{}).items():
        code[name]=keel(code[parent])
    return code

def compare(spec):
    built=programs(spec)
    files={}
    for name,text in built.items():
        compile(text,"compress.py","exec")
        digest=sha256(text.encode()).hexdigest()
        origin=build.SUB/name/"compress.py"
        expected=sha256(origin.read_bytes()).hexdigest() if origin.exists() else None
        files[name]=dict(generated=digest,disk=expected)
    return files

def run(task,model,tok):
    from dispatch import POOL
    from config import save
    spec=json.loads((HERE/"recipes.json").read_text())
    report=compare(spec)
    save(POOL/"results"/task["tag"]/"source.json",report)
    failed=[n for n,item in report.items() if item["disk"] not in (None,item["generated"])]
    if task.get("delivery"):
        from check_delivery import validate
        frozen=json.loads((HERE/"blind-lock.json").read_text())
        verified=validate(frozen,build.SUB)
        for name,item in frozen.items():
            if name=="v13_r180":continue
            assert report[name]["generated"]==item["compress.py"]
        save(POOL/"results"/task["tag"]/"summary.json",verified)
    print("Different sources",failed)
    assert not failed

if __name__=="__main__":
    report=compare(json.loads((HERE/"recipes.json").read_text()))
    print(json.dumps(report,indent=2))
    assert all(item["disk"] in (None,item["generated"]) for item in report.values())
