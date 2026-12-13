"""Small calibration reduction tasks executed on a resident worker."""
import importlib
from dispatch import POOL
def run(task,model,tok):
    import trained_build
    importlib.reload(trained_build)
    if task["op"]=="anchor":
        import anchor
        return importlib.reload(anchor).run(task,model,tok)
    if task["op"]=="keel_margin":
        import keel_margin
        return importlib.reload(keel_margin).run(task,model,tok)
    if task["op"]=="difficulty":
        import difficulty
        return importlib.reload(difficulty).run(task,model,tok)
    if task["op"]=="gainstudy":
        import gainstudy
        return importlib.reload(gainstudy).run(task,model,tok)
    if task["op"]=="duetcheck":
        from duet_build import program,SUB
        code=program((SUB/"asp_dynamic"/"compress.py").read_text())
        print("built",len(code))
        return
    if task["op"]=="alternate":
        import alternate
        return importlib.reload(alternate).run(task,model,tok)
    if task["op"]=="evidence":
        import evidence
        return importlib.reload(evidence).run(task,model,tok)
    if task["op"]=="rebuild":
        import rebuild
        return importlib.reload(rebuild).run(task,model,tok)
    if task["op"]=="wire_check":
        import wire_check
        return importlib.reload(wire_check).run(task,model,tok)
    if task["op"]=="rate_estimate":
        import rate_estimate
        return importlib.reload(rate_estimate).run(task,model,tok)
    if task["op"]=="stream":
        import stream_build
        return importlib.reload(stream_build).run(task,model,tok)
    if task["op"]=="legacy":
        import legacy
        return importlib.reload(legacy).run(task,model,tok)
    if task["op"]=="panels":
        import panels
        return importlib.reload(panels).run(task,model,tok)
    if task["op"]=="wire_ruler":
        import wire_ruler
        return importlib.reload(wire_ruler).run(task,model,tok)
    if task["op"]=="wire_audit":
        import wire_audit
        return importlib.reload(wire_audit).run(task,model,tok)
    if task["op"]=="choose_release":
        import choose_release
        return importlib.reload(choose_release).run(task,model,tok)
    if task["op"]=="time_audit":
        import time_audit
        return importlib.reload(time_audit).run(task,model,tok)
    if task["op"]=="paired_answers":
        import paired_answers
        return importlib.reload(paired_answers).run(task,model,tok)
    if task["op"]=="handoff":
        import handoff
        return importlib.reload(handoff).run(task,model,tok)
    if task["op"]=="legacy_check":
        import legacy_check
        return importlib.reload(legacy_check).run(task,model,tok)
    if task["op"]=="overview":
        import overview
        return importlib.reload(overview).run(task,model,tok)
    if task["op"]=="compatibility":
        import compatibility
        return importlib.reload(compatibility).run(task,model,tok)
    if task["op"]=="distribution":
        import distribution
        return importlib.reload(distribution).run(task,model,tok)
    if task["op"]=="external":
        import external
        return importlib.reload(external).run(task,model,tok)
    if task["op"]=="rgroups":
        import reggroups
        return importlib.reload(reggroups).run(task)
    if task["op"]=="spectra":
        import spectra
        return importlib.reload(spectra).run(task,model,tok)
    if task["op"]=="tutor":
        import tutor
        return importlib.reload(tutor).run(task,model,tok)
    if task["op"]=="pooled":
        import pooled
        return importlib.reload(pooled).run(task,model,tok)
    if task["op"]=="rate_choice":
        import rate_choice
        return importlib.reload(rate_choice).run(task,model,tok)
    if task["op"]=="prompt":
        import prompt
        return importlib.reload(prompt).summarize(task["source"])
    if task["op"]=="english":
        import math
        from config import save,read
        for name in task["runs"]:
            d=POOL/"results"/name
            rows=[read(path) for path in sorted(d.glob("*.json")) if path.stem not in ("run","summary")]
            result={}
            for kind in ("all",*sorted(set(r["kind"] for r in rows))):
                group=[r for r in rows if r["kind"]==kind or kind=="all"]
                result[kind]={}
                for key in group[0]["results"]:
                    a=[g["results"][key] for g in group]
                    report={k:round(math.fsum(v[k] for v in a),4) for k in ["lb","exact","contains","f1"] if k in a[0]}
                    report.update(n=len(a))
                    if "ratio" in a[0]:
                        report["ratio"]=round(sum(g["length"] for g in group)/sum(g["length"]/v["ratio"] for g,v in zip(group,a)),2)
                    result[kind][key]=report
            save(d/"summary.json",result)
            print(name,result["all"])
        return
    if task["op"]=="regress":
        from regress import summarize
        return summarize(task["source"])
    if task["op"]=="merge":
        trained_build.export(task["learn"],POOL/"results",task["name"],task.get("epoch",-1))
    else:
        raise ValueError(task)
