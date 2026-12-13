"""Summarize symbol recovery and parent eligibility without storing inputs."""
from collections import defaultdict
from config import read,save,sha
from dispatch import POOL

def run(task,model,tok):
    root=POOL/"results"
    result={}
    for tag in task["runs"]:
        d=root/tag
        spec=read(d/"run.json")
        parts=[d/f"{j}.json" for j in range(spec["parts"])]
        rows=[r for p in parts for r in read(p)]
        assert len(rows)==spec["count"]
        groups=defaultdict(list)
        for r in rows:
            groups["all"].append(r)
            if "task" in r: groups[r["task"]].append(r)
        stats={}
        for label,samples in groups.items():
            sub=dict(count=len(samples),tokens=sum(r["n"] for r in samples))
            for name in ("asp_sail","asp_tideway"):
                cases=[r["details"][name] for r in samples]
                sub[name]=dict(bytes=sum(c["size"] for c in cases),
                               invalid_parents=sum(c["bad"] for c in cases),
                               eligible_parents=sum(c["parents"] for c in cases),
                               key_errors=sum(c["errors"][0] for c in cases),
                               value_errors=sum(c["errors"][1] for c in cases),
                               packets_with_errors=sum(max(c["errors"])>0 for c in cases))
            smaller=sub["asp_tideway"]
            assert smaller["packets_with_errors"]==0 and smaller["invalid_parents"]==0
            sub["saving"]=1.-smaller["bytes"]/sub["asp_sail"]["bytes"]
            stats[label]=sub
        result[tag]=dict(groups=stats,hashes=[sha(f) for f in parts])
    save(root/task["tag"]/"summary.json",result)
    lines=["# 修正 int32 參考位置排序後的無損傳輸檢查","",
        "編碼器先固定同一個邏輯封包，再以舊快速排序和修正版分別做熵編碼及解碼。"
        "逐件比對 PQ 符號表、共享碼、量化尺度、位移、邊界與可見性資料。候選位置若不比目前的列早，就違反了參考鏈的假設。"
        "候選不一定真的會被引用。只有解出的碼和原始邏輯封包不同，才算符號錯誤。","",
        "| 測試 | 件數 | 舊版有錯封包 | 舊版 K／V 符號錯誤 | 新版有錯封包 | 舊版 bytes | 新版 bytes | 節省 |",
        "|---|---:|---:|---:|---:|---:|---:|---:|"]
    for tag,t in result.items():
        for kind,g in t["groups"].items():
            a,b=g["asp_sail"],g["asp_tideway"]
            lines.append(f"| {tag} {kind} | {g['count']} | {a['packets_with_errors']} | "
                         f"{a['key_errors']:,}／{a['value_errors']:,} | {b['packets_with_errors']} | "
                         f"{a['bytes']:,} | {b['bytes']:,} | {g['saving']*100:.2f}% |")
    lines+=["","測試的舊版為本次開發的快速 int32 實作。v13_exact 原本的 int64 排序不受這項錯誤影響。"
            "修正前的開發測試不能直接當作修正後版本的正式得分。",""]
    (root/task["tag"]/"report.md").write_text("\n".join(lines))
