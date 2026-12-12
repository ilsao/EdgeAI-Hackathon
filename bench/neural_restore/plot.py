"""Plot only within-cohort Pareto comparisons of actual serialized size and quality."""
import json
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

OUT=Path(__file__).resolve().parent/"results"
stages=[(d,t) for d,t in [("refine","Development pilot"),("development","Full development"),
                            ("validation","Fixed validation")] if (OUT/d/"metrics.json").exists()]
plt.rcParams.update({"font.size":9,"axes.spines.top":False,"axes.spines.right":False,
                     "pdf.fonttype":42,"axes.axisbelow":True})
fig,axs=plt.subplots(1,len(stages),figsize=(3.6*len(stages),3.15),squeeze=False,sharey=True)
palette={"Base submission":("#222222","*"),"Eviction control":("#0072B2","s"),
         "RestoreKV+":("#D55E00","o")}
for ax,(directory,title) in zip(axs[0],stages):
    data=json.loads((OUT/directory/"metrics.json").read_text())
    stats=data["stats"]
    frontier=sorted(((stats[k]["ratio"],stats[k]["perf"]) for k in data["frontier"]))
    ax.plot(*zip(*frontier),ls="--",lw=.8,c="#777777",zorder=1)
    cases=next(iter(stats.values()))["n"]
    for name,arm_stats in stats.items():
        role="Base submission" if name=="plus3_fast" else ("Eviction control" if name.endswith("-r0") else "RestoreKV+")
        color,marker=palette[role]
        ax.scatter(arm_stats["ratio"],arm_stats["perf"],s=82 if role=="Base submission" else 32,
                   color=color,marker=marker,alpha=.88,zorder=4 if role=="Base submission" else 3)
    ax.axhline(95,c="#666666",lw=.8,ls=":")
    ax.set_title(f"{title} (n = {cases})")
    ax.set_xlabel("Serialized compression ratio (×)")
    ax.grid(axis="y",alpha=.17)
axs[0,0].set_ylabel("Performance relative to BF16 (%)")
for label,(color,marker) in palette.items():
    axs[0,0].scatter([],[],s=45,c=color,marker=marker,label=label)
fig.legend(*axs[0,0].get_legend_handles_labels(),loc="lower center",ncol=3,frameon=False)
fig.tight_layout(rect=(0,.13,1,1))
fig.savefig(OUT/"pareto.pdf",bbox_inches="tight")
