"""Aggregate matched LongBench runs without averaging ratios or silently dropping jobs."""
import ast
import csv
import hashlib
import json
import os
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
OUT = HERE / "results"
WORK = Path(os.getenv("KV_WORK", f"/work/{os.getenv('USER')}/edgeai-kv"))
MODES = ("deflate", "zstd", "field_zstd")
HELD_MODES = (*MODES, "deflate_joint")
TEST = ("A", "B", "C", "fresh")


def read(path):
    return json.loads(path.read_text())


def indexed(folder, replacement=None):
    replacement = replacement or {}
    rows = [r for i in range(16) for r in read(replacement.get(i,folder) / f"{i}.json")]
    result = {r["id"]: r for r in rows}
    assert len(result) == len(rows) == 100, folder
    return result


def write_csv(name, rows):
    with (OUT / name).open("w", newline="") as f:
        writer = csv.DictWriter(f, list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def bootstrap(rows, points):
    # Paired item resampling within each cohort/task preserves the quota and BF16 denominator.
    by_task = defaultdict(list)
    for i, r in enumerate(rows):
        by_task[r["stage"], r["task"]].append(i)
    rng = np.random.default_rng(6519)
    den = np.array([r["ref_score"] for r in rows])
    num = np.asarray(points)
    n, d = np.zeros(4000), np.zeros(4000)
    for ids in by_task.values():
        ix = rng.choice(ids, (4000, len(ids)))
        n += num[ix].sum(1)
        d += den[ix].sum(1)
    return np.quantile(100 * n[d > 0] / d[d > 0], [.025, .975]).tolist()


def metrics(rows):
    secs = np.array([r["total_s"] for r in rows])
    raw = sum(r["raw"] for r in rows)
    size = sum(r["bytes"] for r in rows)
    points = [r["score"] for r in rows]
    ref = sum(r["ref_score"] for r in rows)
    retrieval = [r for r in rows if r["task"].startswith("passage_retrieval")]
    peaks = [r["peak"] for r in rows if r["peak"] is not None]
    return dict(n=len(rows), raw=raw, bytes=size, ratio=raw/size, points=sum(points), ref=ref,
                perf=100*sum(points)/ref if ref else None, ci=bootstrap(rows, points),
                retrieval=sum(r["score"] for r in retrieval), retrieval_n=len(retrieval),
                mean=secs.mean(), p95=np.quantile(secs,.95), maximum=secs.max(),
                timeouts=int(np.count_nonzero(secs>60)), GiB=max(peaks)/2**30 if peaks else None)


def matched(left, right):
    a = {r["id"]: r for r in left}
    assert a.keys() == {r["id"] for r in right}
    delta = []
    for r in right:
        old = a[r["id"]]
        assert (old["cut"], old["raw"], old["ref_score"]) == (r["cut"], r["raw"], r["ref_score"])
        delta.append(r["score"] - old["score"])
    return dict(bytes_pct=100*(sum(r["bytes"] for r in right)/sum(r["bytes"] for r in left)-1),
                delta=100*sum(delta)/sum(r["ref_score"] for r in right), ci=bootstrap(right,delta),
                same=sum(a[r["id"]]["prediction"] == r["prediction"] for r in right))


def row(stage, name, mode, r, w):
    return dict(stage=stage, arm=name, wire=mode, id=r["id"], task=r["task"], cut=r["cut"],
                execution_job=r.get("execution_job",r.get("job",r.get("producer_job"))),
                raw=r["raw"], ref_score=r["ref_score"], bytes=w["bytes"], score=w["score"],
                total_s=w["total_s"], peak=w.get("peak"), produce_s=w.get("produce_s"),
                read_s=w.get("read_s"), gen_s=w.get("gen_s"), prediction=w["prediction"])


def collect(jobs, winner):
    groups = defaultdict(list)
    components = defaultdict(Counter)
    choices = []
    audits = Counter()
    folders = WORK/"kvzip_stack"
    dev = indexed(folders/jobs["dev"])
    historical = indexed(WORK/"razor_stack/1012319/original_delayed")
    entropy = indexed(WORK/"guard_entropy/1012605/original_delayed")
    for key, r in historical.items():
        baseline = entropy[key]
        assert all(t["raw"] == r["raw"] and t["cut"] == r["cut"] for t in [baseline, dev[key]])
        assert r["ref_score"] == dev[key]["ref_score"]
        for mode in MODES:
            w = r["razor_guarded"] if mode == "deflate" else baseline[mode]
            provenance = "1012319" if mode=="deflate" else "1012605"
            groups["dev","g0",mode].append(row("dev","g0",mode,{**r,"execution_job":provenance},w))
    seen = set(dev)
    for stage in ("dev","ablation",*TEST):
        replacements = ({i:folders/jobs["ablation_7_12_comparison"] for i in range(7,13)}
                        if stage=="ablation" and "ablation_7_12_comparison" in jobs else {})
        if stage=="ablation" and "ablation_9_repair" in jobs:
            replacements[9]=folders/jobs["ablation_9_repair"]
        data = dev if stage == "dev" else indexed(folders/jobs[stage],replacements)
        if stage == "ablation":
            assert data.keys() == dev.keys()
        elif stage in TEST:
            assert seen.isdisjoint(data)
            seen.update(data)
        for r in data.values():
            expected_jobs = {jobs[stage],*(folder.name for folder in replacements.values())}
            assert r["job"] in expected_jobs and r["raw"] == 36*2*8*r["cut"]*128*2
            if stage in TEST:
                assert set(r["arms"]) == {winner,"g1"}
            for name, item in r["arms"].items():
                choices.append(dict(stage=stage,arm=name,id=r["id"],task=r["task"],cut=r["cut"],
                                    replay_s=item["replay_s"],numeric_s=item["numeric_s"],**item["selection"]))
                expected = {"deflate"} if stage=="ablation" else set(HELD_MODES if stage in TEST else MODES)
                assert set(item["wires"]) == expected
                for mode, w in item["wires"].items():
                    assert w["prediction"] == item["wires"]["deflate"]["prediction"]
                    assert sum(w["parts"].values()) == w["bytes"]
                    if mode != "deflate":
                        audits[stage] += 1
                    k = (stage,name,mode)
                    groups[k].append(row(stage,name,mode,r,w))
                    components[k].update(w["parts"])
    assert len(seen) == 500
    pooled = {}
    for mode in HELD_MODES:
        for name in ("g1",winner):
            pooled["pooled",name,mode] = [r for s in TEST for r in groups[s,name,mode]]
    return groups, pooled, components, choices, audits


def hardware_check(jobs):
    if "ablation_7_12_comparison" not in jobs:
        return {}
    primary=WORK/"kvzip_stack"/jobs["ablation"]
    repeat=WORK/"kvzip_stack"/jobs["ablation_7_12_comparison"]
    stats={}
    for i in range(7,13):
        folder=WORK/"kvzip_stack"/jobs["ablation_9_repair"] if i==9 and "ablation_9_repair" in jobs else repeat
        twin=read(folder/f"{i}.json")
        summary={"repeat_n":len(twin),"original_n":0}
        path=primary/f"{i}.json"
        if path.exists():
            old={r["id"]:r for r in read(path)}
            assert old.keys()=={r["id"] for r in twin}
            a,b=[],[]
            identical=0
            for r in twin:
                for arm,data in r["arms"].items():
                    x=old[r["id"]]["arms"][arm]["wires"]["deflate"]
                    y=data["wires"]["deflate"]
                    a.append(x["total_s"])
                    b.append(y["total_s"])
                    identical+=x["prediction"]==y["prediction"]
            summary.update(original_n=len(old),n_arm_samples=len(a),same_predictions=identical,
                           original_mean=float(np.mean(a)),repeat_mean=float(np.mean(b)),
                           original_timeouts=sum(t>60 for t in a),repeat_timeouts=sum(t>60 for t in b))
        stats[str(i)]=summary
    snapshot=OUT/"hardware-runs.json"
    if snapshot.exists():
        for shard,entries in read(snapshot).items():
            stats[shard]["scheduler"]=entries
    return stats


def pareto(stats, allowed):
    keys = [k for k in stats if k[0] in ("dev","ablation") and (not allowed or k[2]=="deflate")]
    def dominates(b,a):
        x = [b["ratio"],b["perf"],-b["p95"]]
        y = [a["ratio"],a["perf"],-a["p95"]]
        return all(l>=r for l,r in zip(x,y)) and any(l>r for l,r in zip(x,y))
    return [k for k in keys if not any(dominates(stats[j],stats[k]) for j in keys)]


def draw(stats, winner):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, (ax, cx, bx) = plt.subplots(1,3,figsize=(13.2,4.1),layout="constrained",
                                     gridspec_kw={"width_ratios":[1.2,1,1]})
    for ax1 in (ax,cx,bx):
        ax1.spines[["top","right"]].set_visible(False)
        ax1.grid(axis="y",alpha=.2)
        ax1.axhline(95,color=".38",lw=.9,ls="--")
        ax1.set_ylabel("LongBench relative performance (%)")
    ax.set_xlabel("Serialized compression ratio (×)")
    ax.set_title("Development · 100 articles")
    colors = {"g0":"#555555","g1":"#CC6677","g2_50":"#117733","g2_30":"#4477AA","g2_20":"#AA4499"}
    for name,color in colors.items():
        vals = [stats["dev",name,m] for m in MODES]
        ax.plot([x["ratio"] for x in vals],[x["perf"] for x in vals],color=color,alpha=.5,lw=1)
        for w, x, mark in zip(MODES,vals,["o","x","s"]):
            ax.scatter(x["ratio"],x["perf"],marker=mark,color=color,s=35,
                       label=w if name=="g0" else None)
        at=min(vals,key=lambda v:v["ratio"])
        ax.annotate(name.upper(),(at["ratio"],at["perf"]),xytext=(0,5),
                    textcoords="offset points",fontsize=8,color=color)
    ax.margins(.14,.22)
    ax.legend(frameon=False,fontsize=8,loc="best")
    cx.set_title("Matched development ablations")
    names = [("dev",winner),("ablation","g3_old"),("ablation","g3_no_razor"),
             ("ablation","g3_dense"),("ablation","g3_int4")]
    for i,(stage,name) in enumerate(names):
        v = stats[stage,name,"deflate"]
        cx.scatter(i,v["perf"],s=33,color="#117733" if i==0 else "#666666")
        cx.annotate(f"{v['ratio']:.1f}×",(i,v["perf"]),xytext=(0,7),
                    textcoords="offset points",ha="center",fontsize=7)
    cx.set_xticks(range(5),["Frozen","Legacy","No Razor","Dense","INT4"],rotation=22)
    cx.set_xlim(-.5,4.5)
    cx.margins(y=.30)
    cx.set_xlabel("Portable DEFLATE · labels show compression")
    bx.set_title("Fixed candidates · portable")
    for shift,arm,color in ((-.10,"g1","#CC6677"),(.10,winner,"#4477AA")):
        for i,s in enumerate((*TEST,"pooled")):
            x=stats[s,arm,"deflate"]
            bx.plot([i+shift,i+shift],x["ci"],color=color,lw=1.3)
            bx.scatter(i+shift,x["perf"],color=color,s=28,zorder=3,label=arm.upper() if i==0 else None)
    bx.legend(frameon=False,fontsize=8)
    bx.set_xticks(range(5),["A","B","C","Fresh","Pooled"])
    bx.set_xlim(-.5,4.5)
    bx.set_xlabel("Paired, task-stratified bootstrap · 95% interval")
    fig.savefig(OUT/"pareto.pdf",bbox_inches="tight")
    plt.close(fig)


def main():
    jobs = read(OUT/"jobs.json")
    freeze = read(OUT/"frozen.json")
    winner = freeze["winner"]
    sequential = read(OUT/"g1-frozen.json")
    artifact_bytes = {}
    for directory,record in (("frozen",freeze),("frozen_g1",sequential)):
        for role,files in record["files"].items():
            for name,digest in files.items():
                path = ROOT/"highrate/kvzip_stack"/directory/role/name
                artifact_bytes.setdefault(record["winner"],{}).setdefault(role,{})[name]=path.stat().st_size
                assert hashlib.sha256(path.read_bytes()).hexdigest() == digest
                assert path.stat().st_size <= (100 if name=="assets.pt" else 1)*2**20
                if role.startswith("portable") and name=="compress.py":
                    allowed={"concurrent","contextlib","pathlib","math","zlib","numpy","torch","transformers"}
                    tree=ast.parse(path.read_text())
                    for node in ast.walk(tree):
                        if isinstance(node,ast.Import):
                            assert all(alias.name.split(".")[0] in allowed for alias in node.names)
                        if isinstance(node,ast.ImportFrom):
                            assert node.level==0 and node.module.split(".")[0] in allowed
    groups, pooled, comp, choices, audits = collect(jobs, winner)
    dispatch_path=OUT/"executions.json"
    if dispatch_path.exists():
        runs=read(dispatch_path)["runs"]
        for stage in TEST:
            assigned={e["job"] for e in runs if e["stage"]==stage}
            rows=groups[stage,winner,"deflate"]
            assert all(r["execution_job"] in assigned for r in rows),stage

    stats = {k:metrics(v) for k,v in {**groups,**pooled}.items()}
    write_csv("samples.csv", [x for rows in groups.values() for x in rows])
    write_csv("selection.csv", choices)
    write_csv("components.csv",[dict(stage=s,arm=a,wire=m,field=f,bytes=b)
                               for (s,a,m),parts in comp.items() for f,b in parts.items()])
    tasks = []
    for (s,a,m),rows in groups.items():
        items = defaultdict(list)
        for r in rows:
            items[r["task"]].append(r)
        for t,v in sorted(items.items()):
            ref=sum(r["ref_score"] for r in v)
            pts=sum(r["score"] for r in v)
            tasks.append(dict(stage=s,arm=a,wire=m,task=t,n=len(v),ref=ref,points=pts,
                              perf=100*pts/ref if ref else None,ratio=sum(r["raw"] for r in v)/sum(r["bytes"] for r in v)))
    write_csv("tasks.csv",tasks)
    base = ("dev",winner,"deflate")
    pairs = [(("dev","g0","field_zstd"),("dev","g1","field_zstd"))]
    pairs.extend([(("dev","g1","deflate"),("dev",a,"deflate")) for a in ("g2_50","g2_30","g2_20")])
    pairs.extend([(("ablation",a,"deflate"),base) for a in ("g3_old","g3_no_razor","g3_dense","g3_int4")])
    pairs.extend([(base,("dev",winner,m)) for m in MODES[1:]])
    diffs = {f"{a[1]}/{a[2]} → {b[1]}/{b[2]}":matched(groups[a],groups[b]) for a,b in pairs}
    control_rows = []
    candidate_rows = defaultdict(list)
    for stage,job in (("B","1013376"),("C","1013212")):
        old = indexed(WORK/"highrate_v1"/job)
        control_rows.extend(row(stage,"plus3_fast","historical",r,r["plus3_fast"]) for r in old.values())
        for arm in ("g1",winner):
            candidate_rows[arm].extend(groups[stage,arm,"deflate"])
    control = {"plus3_fast":metrics(control_rows)}
    for arm,rows in candidate_rows.items():
        control[arm]=metrics(rows)
        control[arm+"_difference"]=matched(control_rows,rows)
    frontier = {label:["/".join(k) for k in pareto(stats,allowed)] for label,allowed in [("portable",True),("all",False)]}
    small = [r for r in groups[base] if r["cut"]<4096]
    strict = metrics([r for r in groups[base] if 4096<=r["cut"]<=16384])
    strict_g1=metrics([r for r in groups["dev","g1","deflate"] if 4096<=r["cut"]<=16384])
    diag = read(OUT/"distortion.json")
    assert diag["job"]==jobs["distortion"]
    errors = {}
    for name in sorted({r["arm"] for r in diag["records"]}):
        group=[r for r in diag["records"] if r["arm"]==name]
        assert sorted(r["n"] for r in group)==[4096,8192,12288,16384]
        energy=np.array([r["energy"] for r in group]).sum(0)
        errors[name]=(energy[:,0]/energy[:,1]).tolist()
    stress=read(WORK/"kvzip_stack"/jobs["stress"]/"0.json")[0]
    assert stress["cut"]==16384 and stress["job"]==jobs["stress"]
    pressure={name:stress["arms"][name]["wires"] for name in ("g1",winner)}
    for wires in pressure.values():
        assert set(wires) == set(HELD_MODES) and len({w["prediction"] for w in wires.values()})==1
    sm=read(WORK/"kvzip_stack"/jobs["smoke"]/"0.json")[0]
    assert sm["cut"]==4608 and len(sm["arms"])==8
    splits=Counter(r["task"] for r in read(OUT/"fresh-ids.json"))
    assert len(splits)==20 and set(splits.values())=={5}
    fresh = indexed(WORK/"kvzip_stack"/jobs["fresh"])
    assert all(fresh[r["id"]]["cut"]==r["prefix"] for r in read(OUT/"fresh-ids.json"))
    hardware = hardware_check(jobs)
    summary=dict(artifact_bytes=artifact_bytes,hardware_check=hardware,winner=winner,selection_rule=freeze["rule"],jobs=jobs,matched_lossless_checks=audits,
                 stats={"/".join(k):v for k,v in stats.items()},diffs=diffs,pareto=frontier,prior_control_BC=control,
                 strict_dev={winner:strict,"g1":strict_g1},distortion=errors,stress=pressure,assets_sha256={winner:freeze["files"],"g1":sequential["files"]})
    (OUT/"summary.json").write_text(json.dumps(summary,ensure_ascii=False,indent=2))
    lines=["# KVzip、RazorAttention、PuzzleKV、MixKVQ 與無損封裝",
           "",f"依完整開發集凍結 `{winner}`。{freeze['rule']}。每個比例用總量計算，壓縮率為原始 BF16 bytes 除以實際 torch.save bytes，Performance 為壓縮分數總和除以同題 BF16 分數總和。G1 也在揭曉留出結果前鎖定，其開發 Performance 達 95%。所有推論使用 H200。",
           "","## 開發集與單項移除","","| 配置 | 封裝 | 壓縮率 | Performance | 檢索得分／題數 | 平均 / P95 / 最大秒 | >60 秒 |",
           "|---|---|---:|---:|---:|---:|---:|"]
    for (s,a,m),v in stats.items():
        if s in ("dev","ablation"):
            lines.append(f"| {a} | {m} | {v['ratio']:.2f}× | {v['perf']:.2f}% | {v['retrieval']:.1f}/{v['retrieval_n']} | {v['mean']:.2f} / {v['p95']:.2f} / {v['maximum']:.2f} | {v['timeouts']} |")
    lines.extend(["",f"沿用開發集 100 題，其中 {len(small)} 題的原版前綴少於 4096 tokens。僅計 4k–16k 前綴的 {strict['n']} 題，{winner} 為 {strict['ratio']:.2f}× / {strict['perf']:.2f}%，G1 為 {strict_g1['ratio']:.2f}× / {strict_g1['perf']:.2f}%。",
                  "","## 各方法的邊際變化","","| 配對方向 | bytes 變化 | Performance 差，百分點 [95% 配對區間] | 答案逐字相同 / 100 |",
                  "|---|---:|---:|---:|"])
    for name,v in diffs.items():
        lines.append(f"| {name} | {v['bytes_pct']:+.2f}% | {v['delta']:+.2f} [{v['ci'][0]:+.2f}, {v['ci'][1]:+.2f}] | {v['same']} |")
    lines.extend(["","G0 直接讀取舊版的原始分片。G0 → G1 採相同的分欄 Zstd 和保留率，payload 的位置長度與補償 metadata 也隨實作改變。G1 → G2 同時改變順序及保留率。G3 以凍結 G2 的相同保留率作逐項移除。開發集區間僅描述題目變異，選模的偏差仍在。",
                  "","## 凍結版本的留出評測","","| 批次 | 封裝 | 壓縮率 | Performance [95%] | 壓縮 / BF16 總分 | 檢索 | 平均 / P95 / 最大秒 | >60 秒 | 峰值 GiB |",
                  "|---|---|---:|---:|---:|---:|---:|---:|---:|"])
    for s in (*TEST,"pooled"):
        for arm,m in [(a,m) for a in ("g1",winner) for m in HELD_MODES]:
            v=stats[s,arm,m]
            lines.append(f"| {s} · {arm} | {m} | {v['ratio']:.2f}× | {v['perf']:.2f}% [{v['ci'][0]:.2f}, {v['ci'][1]:.2f}] | {v['points']:.2f} / {v['ref']:.2f} | {v['retrieval']:.1f}/{v['retrieval_n']} | {v['mean']:.2f} / {v['p95']:.2f} / {v['maximum']:.2f} | {v['timeouts']} | {v['GiB']:.2f} |")
    lines.extend(["","同一批 B/C 共 200 題，與既有可提交候選直接配對。","","| 可提交配置 | B/C 壓縮率 | B/C Performance | 平均 / P95 / 最大秒 |","|---|---:|---:|---:|"])
    for label in ("plus3_fast","g1",winner):
        v=control[label]
        lines.append(f"| {label} | {v['ratio']:.2f}× | {v['perf']:.2f}% | {v['mean']:.2f} / {v['p95']:.2f} / {v['maximum']:.2f} |")
    for arm in ("g1",winner):
        dv=control[arm+"_difference"]
        lines.extend(["",f"從 plus3_fast 改用 {arm}，B/C 的 bytes 變動 {dv['bytes_pct']:+.2f}%，Performance 變動 {dv['delta']:+.2f} 百分點，配對 95% 區間 [{dv['ci'][0]:+.2f}, {dv['ci'][1]:+.2f}]。"])
    lines.extend(["","新盲測上各配置總分相對 BF16 下降最多的三個任務，每個任務五題。","","| 配置 | 任務 | 壓縮總分 | BF16 總分 | 差值 |","|---|---|---:|---:|---:|"])
    qualifies = []
    for arm in ("g1",winner):
        observed = stats["fresh",arm,"deflate"]
        if observed["ratio"]>=30 and observed["perf"]>=95 and observed["timeouts"]==0:
            qualifies.append(arm)
        subset = [t for t in tasks if (t["stage"],t["arm"],t["wire"])==("fresh",arm,"deflate")]
        for t in sorted(subset,key=lambda t:t["points"]-t["ref"])[:3]:
            lines.append(f"| {arm} | {t['task']} | {t['points']:.2f} | {t['ref']:.2f} | {t['points']-t['ref']:+.2f} |")
    outcome = "、".join(qualifies) if qualifies else "兩組皆未同時達標"
    lines.extend(["",f"新盲測以 30×、95% 與 H200 全題 ≤60 秒為三項門檻，結果為{outcome}。A/B/C 曾用於先前研究；fresh 於本輪選模前鎖定。區間依批次與任務分層，用同題 BF16 分母重抽 4,000 次。檢索欄為中英文 passage_retrieval 的 LongBench 得分總和。",
                  "","## 實際儲存與選位","","| 留出 400 題 | 原始 BF16 bytes | torch.save bytes | 對 portable 節省 |",
                  "|---|---:|---:|---:|"])
    for arm,m in [(a,m) for a in ("g1",winner) for m in HELD_MODES]:
        v=stats["pooled",arm,m]
        lines.append(f"| {arm} · {m} | {v['raw']:,} | {v['bytes']:,} | {100*(1-v['bytes']/stats['pooled',arm,'deflate']['bytes']):.2f}% |")
    lines.extend(["","| 凍結 G2 portable 的欄位 | bytes | 占比 |","|---|---:|---:|"])
    parts=Counter()
    for s in TEST:
        parts.update(comp[s,winner,"deflate"])
    labels={"K_field0":"K 精確首尾","V_field0":"V 精確首尾","K_field1":"K 左因子","V_field1":"V 左因子","K_field2":"K 通道排列","K_field3":"K BF16 係數","K_field4":"K 4-bit 係數與 scales","K_field5":"K 2-bit 係數與 scales","V_field2":"V 2-bit 係數與 scales","archive_and_layout":"torch.save、形狀、長度、補償與封裝 metadata"}
    for key,count in parts.most_common():
        lines.append(f"| {labels[key]} | {count:,} | {100*count/sum(parts.values()):.2f}% |")
    lines.extend(["","單一 Zstd frame 跨欄位壓縮，只能直接歸屬聯合資料流和 metadata。零填充的 factor lane 計入實際檔案大小。",
                  "","| 開發配置 | 實際儲存 head-token | 還原可見 head-token | 普通 head 的自由選位落在原始中段 | 套用中段補償的 head／每題平均 |","|---|---:|---:|---:|---:|"])
    for name in ("g1","g2_50","g2_30","g2_20","g3_no_razor"):
        xs=[r for r in choices if r["stage"] in ("dev","ablation") and r["arm"]==name]
        den=sum(r["cut"]*288 for r in xs)
        sums=Counter()
        for x in xs:
            sums.update({k:x[k] for k in ("stored","visible","free_topk_in_middle","ordinary_free_topk","active_heads")})
        lines.append(f"| {name} | {100*sums['stored']/den:.2f}% | {100*sums['visible']/den:.2f}% | {100*sums['free_topk_in_middle']/sums['ordinary_free_topk']:.2f}% | {sums['active_heads']/len(xs):.1f} |")
    lines.extend(["","自由選位以同一個 head 的預算和同一張 score map 做反事實 top-k；G2 的普通 head 實際從可見區間選位。可見 head-token 含按原長展開的均值。","",
                  "## 獨立誤差探針","","在四篇額外合成文章（4,096–16,384 tokens）編碼完成後，用接下來 16 tokens 的 queries 測第 0、4、…、32 層及全部 KV heads。K、V、logit NMSE 在實際還原的座標計算，含中段補償；attention output NMSE 以完整原始文章為分母並包含 eviction 的影響。各列先加總誤差能量與參考能量再相除。","",
                  "| 配置 | K NMSE | V NMSE | logit NMSE | 完整 attention output NMSE |","|---|---:|---:|---:|---:|"])
    for name,values in errors.items():
        lines.append("| "+name+" | "+" | ".join(f"{x:.4f}" for x in values)+" |")
    lines.extend(["","## 直接介面與無損驗證","",f"4,608-token smoke 通過八個配置。新跑的開發與留出評估合計 {sum(audits.values()):,} 次逐題配對比對均通過原始欄位 SHA-256、還原 BF16、head mask 和 greedy 生成逐字一致檢查。歷史 G0 獨立重用。16,384-token 直接介面含 64-token 答案上限。","",
                  "| 壓測封裝 | 壓縮率 | 完整秒 | H200 峰值 GiB |","|---|---:|---:|---:|"])
    for arm,wires in pressure.items():
        for m,w in wires.items():
            lines.append(f"| {arm} · {m} | {stress['raw']/w['bytes']:.2f}× | {w['total_s']:.2f} | {w['peak']/2**30:.2f} |")
    lines.extend(["","| 候選 | 可上傳封裝 | compress.py bytes | assets.pt bytes |","|---|---|---:|---:|"])
    for name,formats in artifact_bytes.items():
        for role,files in formats.items():
            if role.startswith("portable"):
                lines.append(f"| {name} | {role} | {files['compress.py']:,} | {files['assets.pt']:,} |")
    if hardware:
        initial=sum(r["original_n"] for r in hardware.values())
        reruns=sum(r["repeat_n"] for r in hardware.values())
        lines.extend(["",f"006、008 兩個 H200 節點載模約 40–43 秒，其他節點約 2–6 秒。在查看這六片的答案前即安排其他 H200 同設定複測。消融主表使用複測 {reruns} 題。原工作中有完整可配對輸出的 {initial} 題保存在原始分片，原節點六片均達到 Slurm 25 分鐘工作時限，缺少完整分片的題不納入品質分數。分片的編碼／解碼進度、節點、狀態及日誌在 [硬體複測紀錄](hardware-runs.json)。另有一次第 9 片遇到其他程序占用 120 GiB 顯存，成功重跑的實際作業為 1014088。"])
    lines.extend(["","只在 H200 實測。場上 RTX 5090 的延遲、總時限及題目分布仍須由官方評測確認。H200 峰值只統計 PyTorch allocated memory。",
                  "","## Pareto 與檔案","","開發題相同時，以壓縮率與 Performance 極大化、P95 完整時間極小化，保留未被支配的配置。"])
    for key,values in frontier.items():
        lines.extend(["",f"- {key}："+"、".join(values)])
    lines.extend(["","[壓縮率與 Performance 圖](pareto.pdf) · [逐題分數與答案](samples.csv) · [逐任務分數](tasks.csv) · [欄位 bytes](components.csv) · [選位診斷](selection.csv) · [數值摘要](summary.json) · [G1 檔案雜湊](g1-frozen.json) · [G2 檔案雜湊](frozen.json) · [實際作業編號](executions.json) · [實驗設定與重跑說明](../README.md)"])
    (OUT/"REPORT.md").write_text("\n".join(lines)+"\n")
    draw(stats,winner)


if __name__ == "__main__":
    main()
