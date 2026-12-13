"""Compare paired frozen release totals, without merging protocols or re-ranking."""
import csv
import hashlib
import io
import json
import math
from pathlib import Path

BASE="v13_r180"
PRIMARY="asp_zephyr"
HERE=Path(__file__).resolve().parent

def read(p):
    return json.loads(p.read_bytes())

def digest(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()

def build(root):
    frozen=read(HERE/"blind-lock.json")
    reports={}
    def report(tag):
        path=root/tag/"summary.json"
        data=read(path)
        reports[tag]=digest(path)
        if "files" in data:
            assert data["files"]==frozen, tag
        return data
    # The original development pool includes selection and an answer join
    # across three separate runs. Fresh replay pools score all versions together.
    original=(root/"select8/run.json").exists()
    if original:
        selection=report("select8")
        assert selection["primary"]==PRIMARY and selection["policy_sha"]==digest(HERE/"decision.md")
        assert selection["dataset_sha"]==digest(root/"pooled8/summary.json")
    else:
        spec=read(root/"accept/run.json")
        assert spec["release"]==frozen and spec["lb"]==["verifylb"] and spec["reg"]==["verifyreg"]
    result=[]
    def put(tag,label,mode,n,name,score,bf16,reference,r,correct,retained,seconds,gib,agreement):
        assert n>0 and 0<bf16<=n and 0<=score<=n and 0<=retained<=correct
        assert math.isclose(r["ratio"],r["raw"]/r["size"])
        gap=100*(score-reference)/bf16
        passed=score>=.95*bf16
        tolerance=gap>=-.2 and score>=.998*reference
        higher=round(r["ratio"],2)>387.68
        result.append(dict(tag=tag,test=label,mode=mode,n=n,codec=name,bf16=bf16,score=score,
                    performance=100*score/bf16,delta_pp=gap,reference=reference,ratio=r["ratio"],
                    raw=r["raw"],size=r["size"],retained=retained,bf16_correct=correct,
                    agreement=agreement,max_seconds=seconds,peak_gib=gib,pass95=passed,
                    within_tolerance=tolerance,above_ratio=higher,joint=passed and tolerance and higher))
    if original:
        agreement=report("textreport")
        assert agreement["accept"]==digest(root/"accept/summary.json")
    for tag,key,label,n in [
        ("accept","all","選版回歸",624),("accept","lb","英文 LongBench",156),
        ("extval","unseen","新文章與新列",422),("extval","quality_seen","舊文章新問題",340),
        ("legacy1","all","舊 LongBench",640),("legacy1","excluding_retrieval","舊 LongBench 排除段落檢索",497)
    ]:
        block=report(tag)[key]
        assert block["questions"]==n
        candidates=block["candidates"]
        for name in frozen:
            v=candidates[name]
            eq=agreement[key]["candidates"][name]["bf16"]/n if original and tag=="accept" else v["agreement"]
            assert eq is not None and 0<=eq<=1
            put(tag,label,"延後",n,name,v["score"],block["bf16"],candidates[BASE]["score"],v,
                v["correct"],v["retained"],v["time_max"],v["peak_gib"],eq)
    for tag,label,n in [("blindrep","代理盲測 EM",200),("repaudit","代理複驗 EM",600)]:
        data=report(tag)
        assert data["n"]==n and data["metric"]=="exact" and data["meta"][0]["files"]==frozen
        for name in frozen:
            v=data["all"][name]
            e=v["exact"]
            put(tag,label,"延後",n,name,e["sum"],e["base"],data["all"][BASE]["exact"]["sum"],
                v,e["correct"],e["retained"],v["time_max"],v["peak_gib"],v["agreement"])
    for tag,label,n,metric in [("certfull","英文 LongBench",156,"lb"),("repfull","代理複驗 EM",600,"exact")]:
        data=report(tag)
        assert data["n"]==n and data["primary"]==metric
        for name in frozen:
            v=data["all"][name]
            e=v[metric]
            put(tag,label,"完整",n,name,e["score"],e["bf16"],e["v13"],v,e["bf16_correct"],
                e["retained"],v["max_seconds"],v["peak_bytes"]/2**30,v["agreement"])
    return dict(checksums=reports,files=frozen,rows=result)

def render(report):
    lines=["# 同題驗收數字","",
      "每一組單獨以同題、同提問時點的 BF16 原始得分合計為分母。滿分保留為兩側同時滿分的題數除以 BF16 滿分題數。"
      "文字一致比對整個解碼文字。達標欄同時要求至少 95%、兩種 v13 容差及高於 387.68×，使用未捨入分數和取兩位的倍率。"
      "表中 H200 時間與顯存取組內最大觀測值。共用模型或同程序多候選的測量無法保證單版在 RTX 5090 的表現。","",
      "| 測試 | 時機 | 題數 | 版本 | 原始分／BF16 | Performance | Δ pp | 倍率 | 滿分保留 | 文字一致 | 最慢秒 | 峰值 GiB | 達標 |",
      "|---|---|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for x in report["rows"]:
        eq="—" if x["agreement"] is None else f'{x["agreement"]*100:.1f}%'
        gate="是" if x["joint"] else "否"
        lines.append(("| {test} | {mode} | {n} | `{codec}` | {score:.3f}／{bf16:.3f} | {performance:.3f}% | "
                      "{delta_pp:+.3f} | {ratio:.2f}× | {retained}／{bf16_correct} | "+eq+
                      " | {max_seconds:.2f} | {peak_gib:.2f} | "+gate+" |").format(**x))
    lines.extend(["","## 壓縮率對提問時機的敏感度","",
      "以下只談容量。設同一題組在兩種流程中的倍率為 Rₐ、Rᵦ，其中 a 代表延後提問而 b 代表完整提問。"
      "若兩組內部分布保持不變，延後提問占原始 KV bytes 的比例為 p，則混合的每單位原始儲存成本為 p/Rₐ + (1−p)/Rᵦ。"
      "據此可求壓縮率恰為 387.68× 的臨界比例。這是同題兩種條件的假設推算，未估計混合分數或官方題型。","",
      "| 題組 | 版本 | 延後 | 完整 | 臨界延後比例 |","|---|---|---:|---:|---:|"])
    for key in ("英文 LongBench","代理複驗 EM"):
        for name in report["files"]:
            points=[x for x in report["rows"] if x["test"]==key and x["codec"]==name]
            assert [x["mode"] for x in points]==["延後","完整"]
            a,b=[x["ratio"] for x in points]
            if a<387.68<b:
                bound=f"{100*(1/387.68-1/b)/(1/a-1/b):.1f}%"
            elif max(a,b)<=387.68:
                bound="兩端都未超過"
            else:
                bound="—"
            lines.append(f"| {key} | `{name}` | {a:.2f}× | {b:.2f}× | {bound} |")
    return "\n".join(lines)+"\n"

def run(task,model,tok):
    from dispatch import POOL
    from config import save
    root=POOL/"results"
    target=root/task["tag"]
    data=build(root)
    save(target/"summary.json",data)
    (target/"report.md").write_text(render(data),encoding="utf-8")
    stream=io.StringIO()
    writer=csv.DictWriter(stream,fieldnames=list(data["rows"][0]))
    writer.writeheader()
    writer.writerows(data["rows"])
    (target/"comparison.csv").write_text(stream.getvalue(),encoding="utf-8")
