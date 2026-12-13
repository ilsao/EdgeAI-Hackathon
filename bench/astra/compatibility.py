"""Audit the frozen three-mode diagnostics against independent-process replay.

No candidate selection. Quantify whether a change in prompt handoff alone can
change a comparison, keeping the actual packet fixed across the three modes.
"""
from pathlib import Path
from collections import Counter
import math

from config import read,save,sha
from dispatch import POOL

HERE=Path(__file__).resolve().parent
ROOT=POOL/"results"
BASE="v13_r180"
POLICIES=("replay","prefill","duplicate")
NAMES=(BASE,"asp_zephyr","asp_keel")

def collect(tag,paired,metric,count,width):
    src=ROOT/tag
    reference=ROOT/paired
    locks=read(HERE/"blind-lock.json")
    identity={n:locks[n] for n in NAMES}
    spec=read(src/"run.json")
    alt=read(src/"summary.json")
    previous=read(reference/"summary.json")
    assert previous["n"]==alt["n"]==count
    assert previous["files"]==locks and alt["meta"]["files"]==identity==spec["locks"]
    assert alt["meta"]["windows"]==[width] and alt["meta"]["selection"]["plan"]==previous["plan"]
    assert alt["meta"]["selection"]["adapter"]==sha(HERE/"handoff.py")
    assert alt["meta"]["source"]==sha(HERE/"alternate.py")
    assert alt["meta"]["selection"]["prompt_source"]==sha(HERE/"prompt.py")
    ordered=alt["meta"]["selection"]["selected"]
    assert len(ordered)==len(set(ordered))==count
    refs={}
    for item in previous["shards"]:
        path=reference/f'{item["part"]}.json'
        assert sha(path)==item["sha"]
        for r in read(path)["rows"]:
            assert r["id"] not in refs
            refs[r["id"]]=r
    assert set(refs)==set(ordered)
    baseline=[]
    counters={n:Counter() for n in NAMES}
    durations={n:{mode:[] for mode in POLICIES} for n in NAMES}
    for i in range(spec["parts"]):
        shard=read(src/f"{i}.json")
        assert shard["meta"]==alt["meta"] and shard["part"]==i
        assert [r["id"] for r in shard["rows"]]==ordered[i::spec["parts"]]
        for r in shard["rows"]:
            ref=refs[r["id"]]
            assert ref["n"]==r["n"] and ref["limit"]==r["limit"]==r["original_limit"]
            assert ref["kind"]==r["kind"]
            baseline.append((r["runs"]["bf16"]["replay"][str(width)]["scores"][metric],
                             ref["scores"]["matched"][metric]))
            for n in NAMES:
                a=r["cost"][n]
                b=ref["cost"][n]
                assert b["raw"]==a["raw"]==147456*r["n"]
                counters[n]["same_size"]+=int(a["size"]==b["size"])
                counters[n]["same_packet"]+=int(a["digest"]==b["sha"])
                value=r["runs"][n]["replay"][str(width)]["scores"][metric]
                counters[n]["same_score"]+=int(math.isclose(value,ref["scores"][n][metric],rel_tol=0,abs_tol=1.e-10))
                for mode in POLICIES:
                    t=r["pre"]+sum(a[k] for k in ("compress","dump","load","restore"))
                    durations[n][mode].append(t+r["runs"][n][mode]["seconds"])
    assert len(baseline)==count
    check_bf=dict(same=sum(math.isclose(a,b,rel_tol=0,abs_tol=1.e-10) for a,b in baseline),
                  diagnostic=math.fsum(a for a,b in baseline),independent=math.fsum(b for a,b in baseline))
    assert math.isclose(check_bf["independent"],previous["all"][BASE][metric]["bf16"],abs_tol=1.e-10)
    result={}
    for n in NAMES:
        group=alt["candidates"][n]["all"]
        assert group["n"]==count
        data=dict(ratio=group["ratio"],**counters[n])
        for mode in POLICIES:
            item=group[mode][str(width)]
            m=item["scores"][metric]
            assert m["bf16"]>0
            ref=alt["candidates"][BASE]["all"][mode][str(width)]["scores"][metric]
            assert m["bf16"]==ref["bf16"]
            if mode=="replay":
                assert math.isclose(m["bf16"],check_bf["diagnostic"],abs_tol=1.e-5)
            gap=100*(m["score"]-ref["score"])/m["bf16"]
            quality=m["performance"]>=95 and gap>=-.2 and m["score"]>=.998*ref["score"]
            data[mode]=dict(**m,delta_pp=gap,same_tokens=item["vs_bf16"]["same"],
                same_as_replay=item["vs_replay"]["same"],bf_same=item["bf16_vs_replay"]["same"],
                joint=quality and round(group["ratio"],2)>387.68,max_seconds=max(durations[n][mode]))
        result[n]=data
    return dict(tag=tag,metric=metric,n=count,reference=paired,baseline=check_bf,diagnostic_sha=sha(src/"summary.json"),
                reference_sha=sha(reference/"summary.json"),candidates=result)

def markdown(reports):
    lines=["# 完整提問與首個答案 token","",
        "每題每版只序列化一份封包，再從同一份還原 KV 比較三種起始方式。這是同一程序中的流程診斷，解碼器使用獨立實例。"
        "主驗收另在新程序讀檔與解碼。英文 LongBench 依原任務評分，600 題代理比較精確命中，兩者都用原本的生成長度上限。","",
        "* 裁切重播會去掉最後一列，在原本位置再送一次末 token。這是完整提問主驗收採用的協定。",
        "* 沿用 prefill 會保留所有列，首個答案 token 由未壓縮的完整 prefill 產生。單 token 答案可能因此直接命中。",
        "* 重複末列會保留原 KV 再送末 token。末位置未被遮罩時，後續可以看到重複的 KV。","",
        "各流程分開計算 BF16 分母。全同為與同流程 BF16 的全部生成 token 一致，包含 EOS。"
        "達標同時要求 Performance ≥ 95%、兩種對 v13 的容差及倍率取到小數第二位後高於 387.68×。"
        "這些條件測試無法揭示 OJ 使用哪一條路徑。"]
    for title,x in reports.items():
        lines.extend(["","## "+title,"","| 起始方式 | 版本 | 得分／BF16 | Performance | Δ pp | 倍率 | 滿分保留 | 全同 | 同時達標 |",
                      "|---|---|---:|---:|---:|---:|---:|---:|---:|"])
        for key,label in zip(POLICIES,("裁切重播","沿用 prefill","重複末列")):
            for n,row in x["candidates"].items():
                m=row[key]
                ok="是" if m["joint"] else "否"
                lines.append(f'| {label} | {n} | {m["score"]:.3f}／{m["bf16"]:.3f} | {m["performance"]:.3f}% | '
                             f'{m["delta_pp"]:+.3f} | {row["ratio"]:.2f}× | {m["retained"]}/{m["bf16_correct"]} | '
                             f'{m["same_tokens"]}/{x["n"]} | {ok} |')
        bf=x["baseline"]
        lines.extend(["",f'與獨立程序的裁切重播逐題比對，BF16 有 {bf["same"]}/{x["n"]} 題得分相同。'
                      f'單程序診斷與獨立程序的分母分別為 {bf["diagnostic"]:.6f} 和 {bf["independent"]:.6f}。'
                      '同得分採絕對誤差不超過 1e−10。浮點運算或序列化差異可能改變位元內容，另列封包大小和主指標得分一致題數。',"",
                      "| 版本 | 題數 | 同 SHA-256 | 同大小 | 同得分 |","|---|---:|---:|---:|---:|"])
        for n,row in x["candidates"].items():
            lines.append(f'| {n} | {x["n"]} | {row["same_packet"]} | {row["same_size"]} | {row["same_score"]} |')
    return "\n".join(lines)+"\n"

def run(task,model,tok):
    result={"英文 LongBench 156 題":collect("handoff","certfull","lb",156,512),
            "短答代理 600 題":collect("repseed","repfull","exact",600,32)}
    dest=ROOT/task["tag"]
    save(dest/"summary.json",result)
    (dest/"report.md").write_text(markdown(result),encoding="utf-8")
