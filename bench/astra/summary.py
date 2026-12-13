"""Aggregate development diagnostics on exactly matched IDs."""
from dispatch import POOL
from config import DATA,read,save
def summarize(rows):
    out={}
    for name in rows[0]["results"]:
        group=[r["results"][name] for r in rows]
        s=lambda k:sum(v.get(k,0) for v in group)
        n=len(group)
        val=dict(n=n,ratio=round(s("raw")/s("size"),2),lat=round((s("enc")+s("dec"))/n,2),peak=round(max(v.get("peak",0) for v in group)/2**30,2))
        if "exact" in group[0]:
            b=sum(v["bf16"]["exact"] for v in group)
            val.update(b=b,em=s("exact"),ret=sum(v["bf16"]["exact"]*v["exact"] for v in group),f1=round(s("f1"),2),agree=s("agree"))
        if s("n"):
            val.update(kl=round(s("kl")/s("n"),4),top=round(100*s("top")/s("n"),2),kl0=round(s("kl0")/n,4),top0=s("top0"))
        out[name]=val
    return out

def run(task,model,tok):
    if task.get("formal"):
        import report,importlib
        return importlib.reload(report).run(task,model,tok)
    ref={r["id"]:r for i in range(16) for r in read(DATA/"v13/1029318"/f"{i}.json")["rows"]}
    for label in task["runs"]:
        d=POOL/"results"/label
        rows=[read(p) for p in sorted(d.glob("*.json")) if p.stem not in ("run","summary")]
        if not rows:continue
        for r in rows:
            base=ref[r["id"]]
            name="v13_r180"
            v=base["versions"][name]
            c=base["cost"][name]
            r["results"]["v13"]=dict(**v,**base["tf"][name],bf16=base["bf16"],agree=v["agreement"],size=c["size"],raw=c["raw"],enc=c["compress"],dec=c["restore"])
        out=dict(all=summarize(rows))
        for key in ("kind","bin"):
            for k in sorted(set(r[key] for r in rows)):
                out[k]=summarize([r for r in rows if r[key]==k])
        save(d/"summary.json",out)
        print(label,out["all"])
