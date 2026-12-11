"""Render the measured development frontier and three disjoint held-out evaluations."""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

RESULTS = Path(__file__).with_name("results")


def load(name):
    return json.loads((RESULTS/name).read_text())


def nondominated(points):
    def dominates(a,b):
        x=(a["ratio"],a["perf"],-a["mean"])
        y=(b["ratio"],b["perf"],-b["mean"])
        return all(i>=j for i,j in zip(x,y)) and x!=y
    return {n for n,p in points.items() if not any(dominates(q,p) for q in points.values())}


def main():
    development=load("dev.json")
    stages=[("Held-out A","holdout.json"),("Held-out B","confirmation.json"),("Held-out C","audit.json")]
    roles={meta["arm"]:r for r,meta in load("final-submissions.json").items()}
    styles={"conservative":("#00746b","o"),"competitive":("#175d9c","s"),"extreme":("#a64e13","^")}
    fig,axes=plt.subplots(2,2,figsize=(11.3,8.1),sharex=True,sharey=True)
    fig.subplots_adjust(left=.075,right=.99,bottom=.14,top=.94,hspace=.28,wspace=.13)
    first,*validation=axes.flat
    front=nondominated(development)
    for name,d in development.items():
        optimal=name in front
        first.scatter(d["ratio"],d["perf"],s=4*d["mean"],marker="o" if optimal else "x",
                      color="#1a658b" if optimal else "#929292",linewidths=1,zorder=2+optimal)
    first.set_title(f"Development · {len(development)} configurations")
    first.legend(handles=[Line2D([],[],marker="o",color="#1a658b",ls="",label="3-objective Pareto set"),
                          Line2D([],[],marker="x",color="#929292",ls="",label="Dominated")],
                 frameon=False,fontsize=8,loc="lower left")
    for ax,(label,file) in zip(validation,stages):
        points=load(file)
        for name,d in points.items():
            role=roles.get(name)
            color,marker=styles.get(role,("#757575","D"))
            lo,hi=d["interval"]
            ax.errorbar(d["ratio"],d["perf"],yerr=[[d["perf"]-lo],[hi-d["perf"]]],
                        color=color,marker=marker,ls="",capsize=2.5,lw=1,ms=(4*d["mean"])**.5,
                        alpha=1 if role else .65,zorder=3 if role else 2)
        ax.set_title(f"{label} · 100 articles")
    for ax in axes.flat:
        ax.axhline(95,color="#a33c38",linestyle="--",linewidth=1,zorder=1)
        ax.grid(axis="y",alpha=.16)
        ax.spines[["top","right"]].set_visible(False)
        ax.set_xlim(0,1.08*max(d["ratio"] for d in development.values()))
    for ax in axes[1]:ax.set_xlabel("Serialized KV compression (×)")
    for ax in axes[:,0]:ax.set_ylabel("LongBench performance (% of BF16)")
    handles=[Line2D([],[],color=styles[r][0],marker=styles[r][1],ls="",label=f"{r.title()} · {n}")
             for n,r in roles.items()]
    handles.append(Line2D([],[],marker="D",color="#757575",ls="",label="Other held-out arms"))
    fig.legend(handles=handles,loc="lower center",bbox_to_anchor=(.5,.045),ncol=4,frameon=False,fontsize=9)
    fig.text(.5,.025,"Marker area scales with mean H200 runtime. Dashed line marks 95%. Bars show stratified 95% bootstrap intervals.",
             ha="center",fontsize=9)
    fig.savefig(RESULTS/"pareto.pdf",bbox_inches="tight")
    plt.close(fig)


if __name__=="__main__":
    main()
