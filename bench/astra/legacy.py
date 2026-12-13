"""Re-run the 640 fixed LongBench validation cases with delayed questions.

train x16: {"legacy":true,"names":["v13_r180", ...]} and optional files
mapping of candidate SHA-256 pairs. The task part is the historical shard,
independent of which resident GPU handles it. Each shard prepares inputs,
encodes, restores/generates (including fresh BF16), and grades in distinct
interpreters. A stats worker calls run with source=<train tag> to audit all
16 shards and write summary.json and report.md in that original directory.
"""

import math
import os
from pathlib import Path
import re
import struct
import subprocess
import sys
from tempfile import TemporaryDirectory
from unittest.mock import patch

from config import BENCH, WORK, read, save, sha
from dispatch import POOL
import pooled
from pooled import BF, V13, check, ratio
import regress


SOURCE = Path(__file__).resolve()
ROOT = POOL / "results"
FIXED = BENCH / "fixed"
PLAN = FIXED / "validation.json"
DIGEST = "4eba47b44071e869a2b25afb7f4d623b7059dadd97440de957f049a7156daf31"
ARCHIVE = BENCH / "sentry192/results/1025858-shards.json"
ARCHIVE_SHA = "3f96487abc3763d403d26bbe6904eef9106e19efad1ea9140eacc41202fa10db"
OFFICIAL = WORK / "LongBench/LongBench"
RETRIEVAL = {"passage_retrieval_en", "passage_retrieval_zh"}
LIMIT = 30 * 2**30
PHASES = ("prepare", "encode", "decode", "grade")
# These versions implement the old prompt, greedy continuation, official
# metrics and the existing, separate-process GPU runner.
HELPERS = {
    "fixed/splits.py": "f6311c822f77910d333bc85f2aec5239aba2d1f13f00658e521813916043e1fa",
    "fixed/pinned.py": "11296479461f47655b454b36b44287b3d6b44a08d3edc37c512f02baa5346c2a",
    "transfer/frozen.py": "11575cf6368c86db28d0436b13792caa48f67372aef58337404ac975e8afb780",
    "common.py": "0adc388a70a4d710d3ebfc5a7a34a4dbdaf5e83326303b2498ea8d0f433ba0b0",
    "prompt_audit.py": "d223d23ddacee2697cf086a87c149d28971267757f4d2d28ce68e663db24e76f",
    "distill/continuation.py": "0037474dec78af7d2b0b5f9fe7be0735a25ef7c3fd07479102cd401321d032ab",
    "evaluate.py": "0b7f58609fe00b8e1d3eb52437a0408d3b7d22d77897138762385ff2bb397b69",
    "rate174/experiment.py": "c4e7f1344e3df762877533ef80673a37710b2ee8bf69d6bfc34d13e15bb2904b",
    "astra/regress.py": "efa32ca25ee0135a36233ae9da59fa8c7be3bd103ed813ed687fdee03b12c04f",
    "astra/profile_kv.py": "be47d682a79ae3213c466fb3dc9b0a264bf25880e0c8d51e908bf28be46b9c48",
}
LB_METRICS = {
    "eval.py": "1a3acfc25d9b053e9bb75c479f7e385d0cb9989f0f7115346b7d632655967721",
    "metrics.py": "e22e2a2662e0f7e683137fa3541f64edb6a801e9138d16d2f3459a6ab9941323",
}


def plan():
    check(sha(PLAN) == DIGEST == read(FIXED/"cohorts.json")["validation"]["sha256"], "plan lock")
    rows = read(PLAN)
    check(len(rows) == len({r["id"] for r in rows}) == len({r["context_sha256"] for r in rows})
          == len({r["prefix_hash"] for r in rows}) == 640, "validation coverage")
    check({r["shard"] for r in rows} == set(range(16)), "shard coverage")
    for r in rows:
        check(r["mode"] == "delayed" and 4096 <= r["cut"] < r["length"] <= 16384
              and r["limit"] > 0 and re.fullmatch("[0-9a-f]+", r["id"]), "metadata", r["id"])
    return rows


def identity(spec):
    check(spec["kind"] == "train" and spec.get("legacy") and spec["parts"] == 16, "run")
    check(re.fullmatch("[a-z0-9_]+", spec["tag"]), "tag")
    check({k:sha(BENCH/k) for k in HELPERS} == HELPERS, "legacy helper lock")
    check({k:sha(OFFICIAL/k) for k in LB_METRICS} == LB_METRICS, "official metric lock")
    files = pooled.locks(spec["names"])
    if "files" in spec:
        check(files == spec["files"], "requested candidate hashes")
    return dict(split="legacy", mode="delayed", tag=spec["tag"], files=files,
                source=sha(SOURCE), plan=DIGEST, helpers=HELPERS, metrics=LB_METRICS,
                run_sha256=sha(ROOT/spec["tag"]/"run.json"))


def old_tools():
    # Only the prepare and grade subprocesses import the historical loader.
    # Keep its original fixed split, compact instructions and LB scorer.
    sys.path.insert(0,str(FIXED))
    import splits
    check(Path(splits.__file__).resolve() == FIXED/"splits.py", "split module")
    return splits


def raw_hashes(rows):
    return {task:sha(WORK/"data"/(task+".jsonl")) for task in sorted({r["task"] for r in rows})}


def prepare(rows, rank, scratch):
    import torch
    splits = old_tools()
    splits.configure("validation")
    with patch.object(splits.f, "shard", rank), patch.object(splits.f, "tmp", scratch):
        check(splits.fixed_batch("validation") == rows, "historical order")
        splits.prepare("validation")
    prefixes = torch.load(scratch/"prefixes", map_location="cpu", weights_only=True)
    for i, (r, prefix) in enumerate(zip(rows,prefixes,strict=True)):
        suffix, limit = torch.load(scratch/f"suffix{i}", map_location="cpu", weights_only=True)
        check(limit == r["limit"], "limit", r["id"])
        for kind, ids, length in (("prefix",prefix,r["cut"]),("suffix",suffix,r["length"]-r["cut"])):
            check(len(ids) == length and splits.digest(ids.tolist()) == r[kind+"_hash"],
                  "tokens", r["id"], kind)
            folder = scratch/kind
            folder.mkdir(exist_ok=True)
            (folder/(r["id"]+"."+kind)).write_bytes(struct.pack(f"<{length}I",*ids.tolist()))
    save(scratch/"inputs.json", raw_hashes(rows))


def process(task, rows, phase, scratch):
    # Reuse regress.process for the 30 GiB allocator limit, checked packets,
    # hook and weight checks, rotated candidate order, and fresh BF16. The
    # compression process only receives token IDs from the prefix folder.
    groups = {r["id"]: [dict(r,doc=r["id"],prefix_sha256=r["prefix_hash"],
                              suffix_sha256=r["suffix_hash"])] for r in rows}
    reader = regress.token_bytes
    def get_tokens(row, prefix):
        check(prefix or phase == "decode", "suffix before decode")
        with patch.object(regress, "DATA", scratch/("prefix" if prefix else "suffix")):
            return reader(row,prefix)
    with patch.object(regress,"token_bytes",get_tokens):
        regress.process(task,phase,groups,scratch)


def history(rows, rank):
    # Pinned used 1019603 for original LB. The later sentry192 audit also
    # retained contains/exact BF16 scores, from its original run 1021049.
    path = WORK/"fixed/1019603"/f"{rank}.json"
    pinned = read(path)
    for r, old in zip(rows,pinned,strict=True):
        check(all(old[k] == v for k,v in r.items()) and old["raw"] == 147456*r["cut"],
              "pinned row",r["id"])
    check(sha(ARCHIVE) == ARCHIVE_SHA, "historical shard manifest")
    [entry] = [x for x in read(ARCHIVE)["rate174"] if x["index"] == rank]
    source = WORK/"rate174"/entry["job"]/f"{rank}.json"
    check(entry["job"] == "1025857" and sha(source) == entry["sha256"], "historical shard", rank)
    original = [x for x in read(source) if x["mode"] == "delayed"]
    archived = {x["id"]: x for x in original}
    check(len(original) == len(archived) == len(rows), "historical coverage")
    for r in rows:
        old = archived[r["id"]]
        check(old["n"] == r["cut"] and old["task"] == r["task"] and old["reference_job"] == "1021049",
              "historical row", r["id"])
    return ({x["id"]: dict(pinned=x["base"], archived=archived[x["id"]]["base"]) for x in pinned},
            dict(pinned=sha(path),archived=entry["sha256"]))


def normalize(s):
    return " ".join(s.casefold().split())


def grade(task, rows, scratch):
    names = [BF,*task["names"]]
    items = {r["id"]: read(scratch/(r["id"]+".json")) for r in rows}
    for key, item in items.items():
        check(set(item["answers"]) == set(names) and item["doc"] == key, "versions", key)
        check(all(set(group)=={key} and isinstance(group[key]["text"],str)
                  for group in item["answers"].values()), "missing predictions", key)
    # Labeled data and historical baselines are opened after generation.
    inputs = raw_hashes(rows)
    check(inputs == read(scratch/"inputs.json"), "changed LongBench sources")
    old, provenance = history(rows,task["part"])
    f = old_tools().f
    labels = f.source(rows,("answers","all_classes"))
    sys.path.insert(0,str(OFFICIAL))
    import metrics
    import eval as official_eval
    check(Path(metrics.__file__).resolve()==(OFFICIAL/"metrics.py").resolve() and
          Path(official_eval.__file__).resolve()==(OFFICIAL/"eval.py").resolve(), "metric module mismatch")
    results = []
    for r in rows:
        key = r["id"]
        item, label = items[key], labels[key]
        check(item["prefix_sha256"] == r["prefix_hash"] and item["cut"] == r["cut"], "packet", key)
        spec = dict(r, answers=label["answers"], classes=label["all_classes"])
        refs = [normalize(a) for a in spec["answers"] if isinstance(a,str) and normalize(a)]
        answers = item["answers"]
        base = answers[BF][key]["text"]
        scores, costs = {}, {}
        for name in names:
            answer = answers[name][key]
            text = answer["text"]
            clean = normalize(text)
            scores[name] = dict(lb=float(f.score(spec,text)), contains=int(any(a in clean for a in refs)),
                                exact=int(clean in refs), agreement=int(text == base))
            target = item["bf16"] if name == BF else item["cost"][name]
            costs[name] = dict(target, decode=answer["decode"],
                               decode_peak=max(answer["peak"],target.get("restore_peak",0)))
        results.append(dict(r, doc=key, scores=scores, cost=costs, **old[key]))
    return dict(rows=results, sources=inputs, history=provenance)


def phase_main(scratch, phase):
    task = read(scratch/"task.json")
    rank = task["part"]
    meta = dict(**identity(task), part=rank, job=os.environ["SLURM_JOB_ID"], host=os.uname().nodename)
    rows = [r for r in plan() if r["shard"] == rank]
    check(phase in PHASES and rows and __debug__, "phase or assertions disabled")
    if phase == "prepare":
        save(scratch/"meta.json",meta)
        prepare(rows,rank,scratch)
        return
    check(read(scratch/"meta.json") == meta, "source changed between phases")
    if phase != "grade":
        process(task,rows,phase,scratch)
        return
    shard = dict(meta, **grade(task,rows,scratch))
    save(ROOT/task["tag"]/f"{rank}.json",shard)
    print(task["tag"], phase, rank, len(rows), flush=True)


def main(task):
    check(re.fullmatch("[a-z0-9_]+",task["tag"]), "tag")
    root = ROOT/task["tag"]
    spec = read(root/"run.json")
    check({k:v for k,v in task.items() if k not in ("ranks","part")} ==
          {k:v for k,v in spec.items() if k!="ranks"}, "run config")
    check(0 <= task["part"] < 16, "shard index")
    with TemporaryDirectory(prefix="legacy-", dir=os.environ["SCRATCH_EVAL"]) as tmp:
        save(Path(tmp)/"task.json",task)
        for phase in PHASES:
            subprocess.run([sys.executable,"-B","-u",str(SOURCE),tmp,phase],check=True,
                           env=dict(os.environ, KV_PROFILE="blend", SCRATCH_EVAL=tmp))


def validate_row(r, ref, names):
    key = r["id"]
    check(r["doc"] == key and all(r[k] == v for k,v in ref.items()),"row identity",key)
    check(set(r["scores"]) == set(r["cost"]) == {BF,*names}, "candidates", key)
    check(r["scores"][BF]["agreement"] == 1, "BF16 agreement", key)
    for version, score in r["scores"].items():
        check(0 <= score["lb"] <= 1 and all(score[k] in (0,1) for k in ("exact","contains","agreement"))
              and score["exact"] <= score["contains"], "score", key, version)
        cost = r["cost"][version]
        fields = ("pre","decode") if version == BF else pooled.PHASES
        check(all(math.isfinite(cost[k]) and cost[k] >= 0 for k in fields), "times", key, version)
        check(all(0 < cost[k] <= LIMIT for k in ("encode_peak","decode_peak")), "memory", key, version)
        if version != BF:
            check(cost["raw"] == 147456*r["cut"] and 0 < cost["size"] <= 2*cost["raw"]
                  and re.fullmatch("[0-9a-f]{64}",cost["sha256"])
                  and 0 < cost["restore_peak"] <= cost["decode_peak"]
                  and 288 <= cost["visible"] <= 288*r["cut"], "packet checks", key, version)


def collect(root, meta, names):
    expected = plan()
    rows, shards, sources = [], [], {}
    for rank in range(16):
        path = root/f"{rank}.json"
        part = read(path)
        check(part["part"] == rank and all(part[k] == v for k,v in meta.items()), "shard metadata", rank)
        refs = [r for r in expected if r["shard"] == rank]
        old, provenance = history(refs,rank)
        check(part["history"] == provenance, "historical provenance",rank)
        check(set(part["sources"]) == {r["task"] for r in refs}, "input files", rank)
        for task,digest in part["sources"].items():
            check(sources.setdefault(task,digest) == digest, "inconsistent source",task)
        for r, ref in zip(part["rows"],refs,strict=True):
            validate_row(r,ref,names)
            check(all(r[k] == v for k,v in old[r["id"]].items()), "historical match",r["id"])
            rows.append(dict(r,group="legacy",metric="lb"))
        shards.append(dict(part=rank, job=part["job"], host=part["host"], sha256=sha(path),
                           history=provenance, questions=len(refs)))
    check(sources == raw_hashes(expected), "LongBench input hashes")
    check(len(rows) == len({r["doc"] for r in rows}) == 640 and
          sum(147456*r["cut"] for r in rows) == 880990765056, "coverage")
    return rows,shards,sources


def subset(rows,names):
    out = pooled.subset(rows,names)
    base = [r["scores"][BF] for r in rows]
    costs = [r["cost"][BF] for r in rows]
    times = sorted(c["pre"] + c["decode"] for c in costs)
    out["baseline"] = dict(score=out["bf16"], contains=sum(s["contains"] for s in base),
        exact=sum(s["exact"] for s in base), correct=sum(s["lb"] == 1. for s in base),
        time_mean=math.fsum(times)/len(times), time_p95=times[math.ceil(.95*len(times))-1],
        time_max=times[-1], peak_gib=max(max(c["encode_peak"],c["decode_peak"]) for c in costs)/2**30)
    out["history"] = dict(pinned_lb=math.fsum(r["pinned"] for r in rows),
        pinned_changes=sum(not math.isclose(r["pinned"],s["lb"],abs_tol=1.e-10)
                           for r,s in zip(rows,base)))
    for key in ("lb","contains","exact"):
        out["history"][key] = dict(archived=math.fsum(r["archived"][key] for r in rows),
            changed=sum(not math.isclose(r["archived"][key],s[key],abs_tol=1.e-10)
                        for r,s in zip(rows,base)))
    draws, cis = pooled.bootstrap([dict(r,metric="contains") for r in rows],names)
    for name,c in out["candidates"].items():
        pred = [r["scores"][name] for r in rows]
        for key in ("contains","exact"):
            total = out["baseline"][key]
            score = sum(s[key] for s in pred)
            kept = sum(a[key] and b[key] for a,b in zip(base,pred))
            diff = score - sum(r["scores"][V13][key] for r in rows)
            c[key] = dict(score=score, bf16=total, performance=ratio(score,total),
                          retained=kept, retention=ratio(kept,total), wins=score-kept,
                          losses=total-kept, delta=diff, delta_pp=ratio(diff,total))
        c["contains"].update(valid_draws=draws,performance_ci95=cis[name]["performance_ci95"],
                             delta_ci95=cis[name]["delta_ci95"])
    return out


def render(out):
    def fmt(x):
        return "—" if x is None else f"{x:.2f}"
    def ci(pair):
        return "—" if pair is None else f"[{pair[0]:.2f}, {pair[1]:.2f}]"
    main, rest = out["all"],out["excluding_retrieval"]
    old = main["history"]
    lines = [
        "# LongBench 舊版延後提問回歸",
        "",
        "沿用固定 validation 的 640 篇、640 題與原 16 分片。這批資料多次用於版本選擇，"
        "結果僅用於歷史回歸。壓縮器只得到固定聊天開頭和文章，問題、任務指令及結尾於獨立還原程序才輸入模型。"
        "前後綴 token、題號、文章及生成上限均核對原清單。每版獨立序列化並逐題 greedy 生成，關閉 thinking。",
        "",
        "分母是本次重跑、相同提問時機的 BF16 得分總和。LongBench 採原版逐任務評分，"
        "包含命中依 rate174 的舊規則把完整回答與各非空答案作 casefold 及空白正規化，"
        "任一答案為子字串即命中。保留數只計 BF16 命中且壓縮後仍命中的題目。分母為零時比例留空。",
        "",
        f"舊 pinned 1019603 的 LongBench 分母為 {old['pinned_lb']:.6f}，本次為 {main['bf16']:.6f}，"
        f"逐題有 {old['pinned_changes']} 題差異。sentry192 的 1025857 驗收分片引用 1021049 的 BF16，"
        f"包含命中為 {old['contains']['archived']:.0f}，本次為 {main['baseline']['contains']}，"
        f"逐題有 {old['contains']['changed']} 題差異。排除 143 題中英文段落檢索後，"
        f"舊包含分母為 {rest['history']['contains']['archived']:.0f}，本次為 {rest['baseline']['contains']}。",
        "",
        "## 配對結果",
        "",
        "各比例以百分數列出，Δ 為 LongBench 相對 v13_r180 的百分點。"
        "長度依提問前的 token 數分為 [4096,8192)、[8192,12288)、[12288,16384]。",
        "",
        "|範圍|題數|版本|LB 分數／分母|LB %|Δ|包含命中／分母|包含 %|保留數／分母|保留 %|壓縮率|",
        "|---|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    groups = [("全部",main),("扣除段落檢索",rest),("段落檢索",out["retrieval"])]
    groups.extend(out["by_task"].items())
    groups.extend(out["by_length"].items())
    groups.extend((k+" 扣檢索",v) for k,v in out["length_without_retrieval"].items())
    for title,group in groups:
        for name, c in group["candidates"].items():
            hit = c["contains"]
            lines.append(f"|{title}|{group['questions']}|{name}|{c['score']:.3f}／{group['bf16']:.3f}|"
                         f"{fmt(c['performance'])}|{fmt(c['delta_pp'])}|{hit['score']}／{hit['bf16']}|"
                         f"{fmt(hit['performance'])}|{hit['retained']}／{hit['bf16']}|"
                         f"{fmt(hit['retention'])}|{c['ratio']:.2f}×|")
    lines += [
        "", "## 敏感度與保留", "",
        f"依任務分層，以文章配對重抽 {out['draws']:,} 次，列出 95% 區間。"
        "LB 滿分保留另以兩版均得 1 分計，與前表的包含命中分開。文字一致率按生成文字與 BF16 完全相同的題數計。",
        "",
        "|範圍|版本|LB % 區間|Δ 區間|包含 % 區間|LB 滿分保留|包含新增／失去|文字一致率 %|",
        "|---|---|---:|---:|---:|---:|---:|---:|",
    ]
    for title,group in groups[:3]:
        for name,c in group["candidates"].items():
            hit = c["contains"]
            lines.append(f"|{title}|{name}|{ci(c['performance_ci95'])}|{ci(c['delta_ci95'])}|"
                         f"{ci(hit['performance_ci95'])}|{c['retained']}／{c['correct']}|"
                         f"{hit['wins']}／{hit['losses']}|{100*c['agreement']:.2f}|")
    lines += [
        "", "## 封包與 H200 耗時", "",
        "壓縮率等於原始總 bytes 除以 torch.save 的總 bytes。秒數涵蓋 prefill、壓縮、序列化、"
        "載入、還原及生成。記憶體為各片同時載入多個候選時的最高配置量。這些是 H200 的測量，"
        "RTX 5090 的 60 秒限制仍須另行驗證。",
        "",
        "|範圍|版本|原始 bytes|封包 bytes|倍率|平均秒|P95 秒|最慢秒|逾 60 秒題數|峰值 GiB|",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for title,group in groups[:2]:
        for name,c in group["candidates"].items():
            lines.append(f"|{title}|{name}|{c['raw']}|{c['size']}|{c['ratio']:.2f}×|"
                         f"{c['time_mean']:.3f}|{c['time_p95']:.3f}|{c['time_max']:.3f}|"
                         f"{c['over60']}|{c['peak_gib']:.2f}|")
    return "\n".join(lines)+"\n"


def run(task,model,tok):
    tag = task["source"]
    check(re.fullmatch("[a-z0-9_]+",tag), "summary source")
    root = ROOT/tag
    spec = read(root/"run.json")
    check(spec["tag"] == tag, "summary tag")
    names = spec["names"]
    meta = identity(spec)
    rows,shards,sources = collect(root,meta,names)
    rest = [r for r in rows if r["task"] not in RETRIEVAL]
    check(len(rest) == 497, "retrieval exclusion")
    def lengths(group):
        bins = ((4096,8192,"4K–8K"),(8192,12288,"8K–12K"),(12288,16385,"12K–16K"))
        return {k:subset(items,names) for lo,hi,k in bins
                if (items:=[r for r in group if lo <= r["cut"] < hi])}
    out = dict(**meta, shards=shards, sources=sources, archive=ARCHIVE_SHA,
               seed=pooled.SEED, draws=pooled.DRAWS, pooled_sha256=sha(Path(pooled.__file__)),
               all=subset(rows,names), excluding_retrieval=subset(rest,names),
               retrieval=subset([r for r in rows if r["task"] in RETRIEVAL],names),
               by_task={k:subset([r for r in rows if r["task"]==k],names)
                        for k in sorted({r["task"] for r in rows})},
               by_length=lengths(rows), length_without_retrieval=lengths(rest))
    check([g["questions"] for g in out["by_length"].values()] == [265,212,163], "length coverage")
    check(out["all"]["history"]["contains"]["archived"] == 270 and
          out["excluding_retrieval"]["history"]["contains"]["archived"] == 127,
          "historical containment denominators")
    save(root/"summary.json",out)
    (root/"report.md").write_text(render(out),encoding="utf-8")
    print("legacy",tag,{k:(c["score"],c["performance"],c["contains"]["performance"],
                          c["ratio"],c["time_max"]) for k,c in out["all"]["candidates"].items()})


if __name__ == "__main__":
    phase_main(Path(sys.argv[1]), sys.argv[2])
