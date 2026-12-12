"""Summarize real archives and paired complete LongBench results; no model execution."""
import csv
import hashlib
import json
import os
import subprocess
from collections import defaultdict
from pathlib import Path

import numpy as np

HERE=Path(__file__).resolve().parent
RES=HERE/"results"
OUT=Path(os.environ["KV_WORK"])/"dckv_pilot"
JOBS=HERE/"jobs.json"
STEPS=["uniform","pca","qat","kl16","kl64"]
CATEGORIES=("validation","holdout","pooled")


def write_csv(file,entries):
    with file.open("w",newline="") as f:
        w=csv.DictWriter(f,sorted(set().union(*(e.keys() for e in entries))))
        w.writeheader()
        w.writerows(entries)


def read(path):
    return json.loads(path.read_text())


def collect(job,extra=None):
    rows=[r for i in range(8) for r in read(OUT/"eval"/(extra or {}).get(str(i),job)/f"{i}.json")]
    assert len(rows)==len({r["id"] for r in rows})==24
    return {r["id"]:r for r in rows}


def stats(items):
    total=sum(x["bytes"] for x in items)
    raw=sum(x["raw"] for x in items)
    ref=sum(x["ref_score"] for x in items)
    points=sum(x["score"] for x in items)
    times=[x["total_s"] for x in items]
    ret=[x for x in items if x["task"].startswith("passage_retrieval")]
    out=dict(n=len(items),bytes=total,raw=raw,ratio=raw/total,bpe=16*total/raw,ref=ref,points=points,
             perf=100*points/ref if ref else None,retrieval=sum(x["score"] for x in ret),ret_n=len(ret),
             mean=np.mean(times),p95=np.percentile(times,95),maximum=max(times),timeouts=sum(t>60 for t in times),
             peak_gib=max(x["peak"] for x in items)/2**30)
    if "code_bytes" in items[0]:
        for field in ("code_bytes","edge_bytes","metadata_bytes"):
            out[field]=sum(x[field] for x in items)
        assert sum(out[k] for k in ("code_bytes","edge_bytes","metadata_bytes"))==total
        out["assets_bytes"]=items[0]["assets_bytes"]
        for field in ("comp_s","dec_s","pref_s","load_s","save_s","gen_s"):
            out[field]=np.mean([x[field] for x in items])
    return out


def paired(rows,method,control):
    r0=np.array([r["ref_score"] for r in rows])
    q=np.array([r["values"][method]["score"]-r["values"][control]["score"] for r in rows])
    rng=np.random.default_rng(108231)
    dif=np.zeros(5000);den=np.zeros_like(dif)
    for split in sorted({r["split"] for r in rows}):
        ids=[i for i,r in enumerate(rows) if r["split"]==split]
        ix=rng.choice(ids,(len(dif),len(ids)))
        dif+=q[ix].sum(1);den+=r0[ix].sum(1)
    return dict(delta=100*q.sum()/r0.sum(),ci=np.quantile(100*dif[den>0]/den[den>0],[.025,.975]).tolist())


def gpu_usage(jobs):
    ids=[jobs["training"],jobs["legacy"],jobs["tensor"],*jobs.get("other_jobs",[])]
    data=subprocess.check_output(["sacct","-X","-P","-n","-j",",".join(ids),"-o","JobID%36,State%30,ElapsedRaw,NodeList%60,AllocTRES%100"],text=True)
    entries=[]
    for line in data.splitlines():
        job,state,elapsed,node,resources=line.strip().split("|")[:5]
        if "gres/gpu=1" in resources:
            assert state not in ("PENDING","RUNNING","COMPLETING"),line
            entries.append(dict(task=job,state=state,node=node,seconds=int(elapsed)))
    return entries


def plot(summary,history,valid):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig,axes=plt.subplots(1,2,figsize=(10,4.3),layout="constrained",sharey=True)
    for ax,split in zip(axes,CATEGORIES[:2]):
        data=summary[split]
        for step,style in [("pca","o--"),("kl64","s-")]:
            keys=[f"{n}-{step}" for n in ("j192","j128","j84","j64","j42")]
            ax.plot([data[k]["ratio"] for k in keys],[data[k]["perf"] for k in keys],style,
                    label=step.upper(),color="#0072B2" if step=="kl64" else "#777777",lw=1.5)
        controls=["j64-uniform","j64-qat","j64-kl16","s16-pca"]
        ax.scatter([data[n]["ratio"] for n in controls],[data[n]["perf"] for n in controls],
                   marker="x",s=25,color="#999999",label="Additional controls")
        for name,m,color in (("s16-kl64","D","#D55E00"),("wide-floor","P","#882255"),("plus3_fast","*","#009E73")):
            x=data[name];ax.scatter(x["ratio"],x["perf"],marker=m,s=75,color=color,label=name)
        front=[n for n in data if not any(other["ratio"]>=v["ratio"] and other["perf"]>=v["perf"] and
                 (other["ratio"]>v["ratio"] or other["perf"]>v["perf"]) for v in [data[n]] for other in data.values())]
        ordered=sorted(front,key=lambda n:data[n]["ratio"])
        ax.plot([data[n]["ratio"] for n in ordered],[data[n]["perf"] for n in ordered],":",color="#882255",label="2D frontier")
        ax.axhline(95,color="#CC6677",lw=1,alpha=.8)
        ax.set_xlabel("Actual serialized compression ratio (×)");ax.set_title(split.title()+" · 12 articles")
        ax.spines[["top","right"]].set_visible(False)
    axes[0].set_ylabel("Relative LongBench Performance (%)")
    axes[1].legend(fontsize=8,frameon=False)
    fig.savefig(RES/"frontier.pdf");plt.close(fig)
    fig,axes=plt.subplots(1,3,figsize=(12,3.8),layout="constrained")
    for name in sorted(history):
        samples=[r for r in history[name]["history"] if r["phase"]=="distill"]
        curve=[np.mean([r["loss"] for r in samples[i:i+8]]) for i in range(0,64,8)]
        axes[0].plot(range(8,65,8),curve,label=name)
        axes[1].plot(range(5),[valid[name][s]["kl"] for s in STEPS],marker=".",label=name)
    for split in CATEGORIES[:2]:
        axes[2].plot(range(5),[summary[split][f"j64-{s}"]["perf"] for s in STEPS],marker="o",label=split)
    axes[0].set(title="Distillation training",xlabel="Update (8-step mean)",ylabel="Training objective",yscale="log")
    axes[1].set(title="Independent continuation probes",ylabel="Output KL (nats)",yscale="log")
    axes[2].set(title="J64 · complete greedy answers",ylabel="Relative Performance (%)")
    for ax in axes[1:]:
        ax.set_xticks(range(5),STEPS,rotation=25)
    for ax in axes:
        ax.spines[["top","right"]].set_visible(False)
    axes[1].legend(ncol=2,fontsize=7,frameon=False)
    axes[2].legend(fontsize=8,frameon=False)
    fig.savefig(RES/"training.pdf");plt.close(fig)


def main():
    RES.mkdir(exist_ok=True)
    jobs=read(JOBS)
    cur=collect(jobs["tensor"],jobs.get("tensor_repairs"))
    old=collect(jobs["legacy"],jobs.get("legacy_repairs"))
    wide=collect(jobs["wide"],jobs.get("wide_repairs"))
    floors=read(OUT/"floors.json")
    (RES/"floor-probes.json").write_text(json.dumps(floors,indent=2))
    assert set(cur)==set(old)=={r["id"] for r in read(HERE/"pilot-ids.json")}
    samples=[]; rows=[]; equality=defaultdict(int); legacy=defaultdict(list)
    for key,r in cur.items():
        prev=old[key]
        assert (prev["cut"],prev["raw"],prev["ref_score"])==(r["cut"],r["raw"],r["ref_score"])
        base={k:r[k] for k in ("id","task","split","cut","raw","ref_score")}
        assert (r["cut"],r["raw"],r["ref_score"])==(wide[key]["cut"],wide[key]["raw"],wide[key]["ref_score"])
        values={**r["arms"],**wide[key]["arms"],"plus3_fast":r["plus3_fast"]}
        rows.append({**base,"values":values})
        for n,w in values.items():
            entry={**base,**w,"method":n}
            if n!="plus3_fast":
                entry["pref_s"]=(wide[key] if n=="wide-floor" else r)["pref_s"]
            if n in prev["arms"]:
                prevw=prev["arms"][n]
                equality[n]+=int(w["prediction"]==prevw["prediction"])
                legacy[n].append({**base,**prevw,"pref_s":prev["pref_s"]})
            samples.append(entry)
    write_csv(RES/"samples.csv",samples)
    methods=sorted(rows[0]["values"])
    summary={}; diffs={};frontiers={};tasks=[]
    for split in CATEGORIES:
        sr=[r for r in rows if split=="pooled" or r["split"]==split]
        ss=[s for s in samples if split=="pooled" or s["split"]==split]
        data={n:stats([s for s in ss if s["method"]==n]) for n in methods}
        summary[split]=data
        diffs[split]={}
        for n in methods:
            if n=="plus3_fast":continue
            controls=["plus3_fast"]
            if n=="wide-floor":
                controls.extend(["j64-kl64","j128-kl64"])
            if n.endswith("kl64"):
                controls.append(n.split("-")[0]+"-pca")
            diffs[split][n]={c:paired(sr,n,c) for c in controls}
        def dominates(v,w):
            return v["ratio"]>=w["ratio"] and v["perf"]>=w["perf"] and v["p95"]<=w["p95"] and (v["ratio"]>w["ratio"] or v["perf"]>w["perf"] or v["p95"]<w["p95"])
        frontiers[split]=[n for n,v in data.items() if not any(dominates(x,v) for x in data.values())]
        if split!="pooled":
            for (method,task) in sorted({(s["method"],s["task"]) for s in ss}):
                its=[s for s in ss if (s["method"],s["task"])==(method,task)]
                ref=sum(s["ref_score"] for s in its);pts=sum(s["score"] for s in its)
                tasks.append(dict(split=split,method=method,task=task,n=len(its),ref=ref,points=pts,perf=pts*100/ref if ref else None))
    write_csv(RES/"tasks.csv",tasks)
    hist={p.parent.name:read(p) for p in OUT.glob("*/training.json")}
    valid={};hrows=[];artifacts=[]
    for name,log in hist.items():
        valid[name]={}
        for stage,probes in log["validation"].items():
            e=np.array([p["energy"] for p in probes]).sum(0)
            nmse=e[:,0]/e[:,1]
            valid[name][stage]={k:np.mean([r[k] for r in probes]) for k in ("kl","rate_proxy","reconstruction")}
            valid[name][stage].update(dict(zip(("K","V","logit","attention_output"),nmse)))
            location=OUT/"tensor"/name/stage/"assets.pt"
            artifacts.append(dict(arm=name,step=stage,path=str(location),bytes=location.stat().st_size,
                                  sha256=hashlib.sha256(location.read_bytes()).hexdigest()))
        hrows.extend([dict(arm=name,**r) for r in log["history"]])
    write_csv(RES/"training.csv",hrows)
    write_csv(RES/"validation.csv",[dict(arm=n,stage=s,**v) for n,d in valid.items() for s,v in d.items()])
    location=OUT/"tensor/wide/floor/assets.pt"
    artifacts.append(dict(arm="wide",step="floor",path=str(location),bytes=location.stat().st_size,sha256=hashlib.sha256(location.read_bytes()).hexdigest()))
    write_csv(RES/"checkpoints.csv",artifacts)
    gpu=gpu_usage(jobs)
    report=dict(stats=summary,paired=diffs,frontier=frontiers,validation=valid,
                legacy_wire={n:stats(a) for n,a in legacy.items()},identical_answers=equality,
                accounting=gpu,gpu_hours=sum(e["seconds"] for e in gpu)/3600,
                training_gpu_hours=sum(e["seconds"] for e in gpu if e["task"].split("_")[0]==jobs["training"])/3600,
                floor_probe_gpu_hours=sum(e["seconds"] for e in gpu if e["task"]==jobs["floor"])/3600,
                calibration={n:log["stats"] for n,log in hist.items()},
                exact_edges_and_shapes=len(rows)*(len(methods)-1),
                independent_wire_checks=sum("wire_max_abs" in w for src in (cur,wide) for r in src.values() for w in r["arms"].values()))
    (RES/"summary.json").write_text(json.dumps(report,indent=2))
    plot(summary,hist,valid)
    lines=["# DCKV standalone pilot 實測","","每批 12 篇原版 LongBench 文章，完整生成後依各任務 metric 計分。驗證批 B、留出批 C 使用相同任務配額。每批檢索共四題。壓縮率與 Performance 都先加總分子和分母再相除。下列為 tensor 封裝。","",
           "| 版本 | B 壓縮率 / Performance | C 壓縮率 / Performance | B / C 檢索得分 | 合併耗時 平均 / P95 / 最大秒 | >60 秒 | 峰值 GiB |",
           "|---|---:|---:|---:|---:|---:|---:|"]
    for n in ["plus3_fast",*[k for k in methods if k!="plus3_fast"]]:
        b,c,v=[summary[s][n] for s in CATEGORIES]
        lines.append(f"| {n} | {b['ratio']:.2f}× / {b['perf']:.2f}% | {c['ratio']:.2f}× / {c['perf']:.2f}% | {b['retrieval']:.1f} / {c['retrieval']:.1f} | {v['mean']:.2f} / {v['p95']:.2f} / {v['maximum']:.2f} | {v['timeouts']} | {v['peak_gib']:.2f} |")
    lines+=["","## 量化後的模型輸出與實際 bytes","","| 最終模型 | 三篇額外續文 KL，PCA → KL64 | K / V NMSE | Logit / attention output NMSE | 全部 24 題 code / 精確首尾 / 封裝 bytes | assets MiB |",
            "|---|---:|---:|---:|---:|---:|"]
    for name in sorted(hist):
        v=valid[name]["kl64"];r=summary["pooled"][name+"-kl64"]
        lines.append(f"| {name} | {valid[name]['pca']['kl']:.4f} → {v['kl']:.4f} | {v['K']:.3f} / {v['V']:.3f} | {v['logit']:.3f} / {v['attention_output']:.3f} | {r['code_bytes']:,} / {r['edge_bytes']:,} / {r['metadata_bytes']:,} | {r['assets_bytes']/2**20:.2f} |")
    lines+=["","NMSE 使用三個未參與訓練的合成前綴（1k、2k、4k），每隔四層取樣，再加總誤差能量與參考能量；K/V/logits 使用完整位置，attention output 用各 KV head 的最後一個 context query（四個 GQA 分支）。輸出 KL 用接下來 16 個 teacher-forced tokens。","","## 配對增益與小樣本不確定性","","| 最終模型 | B 相對 PCA 的百分點差 [95%] | C 相對 PCA 的百分點差 [95%] | C 相對 plus3_fast 的百分點差 [95%] |","|---|---:|---:|---:|"]
    for name in sorted(hist):
        k=name+"-kl64";p=name+"-pca"
        def fmt(v):return f"{v['delta']:+.1f} [{v['ci'][0]:+.1f}, {v['ci'][1]:+.1f}]"
        lines.append(f"| {name} | {fmt(diffs['validation'][k][p])} | {fmt(diffs['holdout'][k][p])} | {fmt(diffs['holdout'][k]['plus3_fast'])} |")
    fdata=summary["pooled"]["wide-floor"]; choice=floors["winner"]
    lines+=["",f"寬 latent 補測固定為 {choice['name']}、步長下限倍率 {choice['factor']}。獨立探針實測 {choice['ratio']:.2f}×，LongBench 24 題實測 {fdata['ratio']:.2f}× / {fdata['perf']:.2f}%。全部 13 組探針的真實 bytes 與兩篇續文 KL 見 [floor-probes.json](floor-probes.json)。",
            "",f"寬 latent 在 B、C 相對 J64-KL64 的 Performance 差為 {fmt(diffs['validation']['wide-floor']['j64-kl64'])}、{fmt(diffs['holdout']['wide-floor']['j64-kl64'])} 百分點。"]
    lines+=["","配對 bootstrap 在同一批內以文章為單位重抽 5,000 次。每批僅 12 篇，區間受任務組成及未壓縮分母影響。","",
            f"第一版使用 Python bytes，第二版使用 uint8 tensor。兩版都重新以 torch.save 實測並完整推論。{sum(equality.values())}/{sum(len(v) for v in legacy.values())} 組共同配置的生成答案逐字相同。全部 {report['exact_edges_and_shapes']} 個新 payload 通過首尾精確與 BF16 形狀檢查；其中 {report['independent_wire_checks']} 次另核對編碼符號、RoPE 逆轉與跨程序還原值。","",
            f"Slurm 累計 {report['gpu_hours']:.3f} H200 GPU-hours，其中 calibration／訓練及其續文驗證為 {report['training_gpu_hours']:.3f}，步長探針為 {report['floor_probe_gpu_hours']:.3f}，其餘為完整問答及修復作業。先前已存在的 calibration、BF16 和 plus3_fast 結果均重用。H200 計時含 prefill、壓縮、存讀、還原和完整生成；官方 RTX 5090 尚無直接測量。","",
            "[壓縮–品質圖](frontier.pdf) · [訓練與驗證曲線](training.pdf) · [逐題與實際 bytes](samples.csv) · [逐任務結果](tasks.csv) · [訓練紀錄](training.csv) · [模型輸出診斷](validation.csv) · [checkpoint 路徑及雜湊](checkpoints.csv) · [Pareto、邊際差與 Slurm accounting](summary.json)"]
    (RES/"pilot.md").write_text("\n".join(lines)+"\n")

if __name__=="__main__":main()
