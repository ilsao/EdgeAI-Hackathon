"""Render the frozen-candidate result and paired ablation from the final reports."""
import csv
import json
from pathlib import Path

HERE=Path(__file__).resolve().parent
R=HERE/"results"
primary="k10-b3-r16"
alt="k10-b3-r4"
control="k10-b3-r0"
base="plus3_fast"
stages={s:json.loads((R/s/"metrics.json").read_text())["stats"] for s in ("refine","development","B","C","validation")}
audit=json.loads((R/"audit.json").read_text())
ledger=json.loads((R/"slurm.json").read_text())
ll=json.loads((R/"lossless.json").read_text())
labels={primary:"10% + RestoreKV（BF16）",alt:"10% + RestoreKV（INT4）",control:"10%，無 restoration",base:"plus3_fast（15%）"}
lines=["# Neural-assisted KV compression 的凍結驗證","",
       "使用原版 LongBench-v1，先對文章執行 prefill 與壓縮，再於獨立程序還原 KV 並完整 greedy 生成。最終 B、C 各 100 題。每篇文章的驗證程序先還原四個配置，之後才開啟問題檔案。兩批過去曾用於其他方法的研究，本輪在候選凍結後才測量兩個 neural 配置。","",
       "| 凍結配置 | 98 題開發（倍率 / P） | B（倍率 / P） | C（倍率 / P） | B+C（倍率 / P） | B+C 檢索 |",
       "|---|---:|---:|---:|---:|---:|"]
for a in (base,control,primary,alt):
    cells=[f"{stages[s][a]['ratio']:.2f}× / {stages[s][a]['perf']:.2f}%" for s in ("development","B","C","validation")]
    w=stages["validation"][a]
    lines.append("| "+" | ".join([labels[a],*cells,f"{w['retrieval']:.0f}/{w['retrieval_n']}"])+" |")
lines+=["","## 儲存成本與回答品質",""]
ab=list(csv.DictReader((R/"validation/ablation.csv").open()))
for a in (primary,alt):
    w=stages["validation"][a];d=next(r for r in ab if r["arm"]==a and r["control"]==control)
    lines.append(f"- {labels[a]} 在相同 10% retention 下增加 {float(d['pp']):+.2f} 個百分點，配對 bootstrap 95% 區間 {d['ci']}。逐題較佳 / 同分 / 較差為 {d['wins']} / {d['ties']} / {d['losses']}。相對 plus3_fast 的差異為 {w['delta']:+.2f} 個百分點，區間 {w['delta_ci']}。")
    lines.append(f"- 原始 {w['raw']:,} bytes 經 {labels[a]} 編碼為 {w['bytes']:,} bytes，restore 欄位每篇平均 {w['restore_bytes'][0]:,.0f} bytes。固定 assets {w['asset_bytes']/2**20:.2f} MiB。")
tasks=list(csv.DictReader((R/"validation/tasks.csv").open()))
by=lambda a:{r["task"]:float(r["points"]) for r in tasks if r["arm"]==a}
for a,c in ((primary,control),(primary,base)):
    x,y=by(a),by(c);diff=sorted(((x[k]-y[k],k) for k in x))
    show=lambda rows:", ".join(f"{k} {d:+.2f}" for d,k in rows)
    lines.append(f"- {labels[a]} 對 {labels[c]} 的任務原始得分差，增加最多為 {show(diff[-3:][::-1])}；減少最多為 {show(diff[:3])}。")
lines+=["","## 時間與記憶體","","| 配置 | 壓縮 / 還原平均秒 | 完整流程平均 / P95 / 最大秒 | >60 秒 | GPU / CPU 峰值 GiB |",
        "|---|---:|---:|---:|---:|"]
for a in (base,control,primary,alt):
    w=stages["validation"][a]
    times=" / ".join(f"{t:.2f}" for t in w["total_s"])
    lines.append(f"| {labels[a]} | {w['enc_s'][0]:.2f} / {w['dec_s'][0]:.2f} | {times} | {w['timeouts']} | {w['peak'][2]/2**30:.2f} / {w['cpu_peak'][2]/2**30:.2f} |")
original=sum(x["fields"][0]["bytes"] for x in ll);planes=sum(x["fields"][1]["bytes"] for x in ll)
lines+=["","CPU RSS 包含驗證器暫存四個配置的 BF16 buffers 與前序作業的高水位。GPU 為 PyTorch allocated 峰值。RTX 5090 尚未實測。驗證額外的 CPU 暫存傳輸與逐題隔離模型載入未計入方法耗時。所有固定 assets、時間與記憶體可見各報告的 metrics.json。","",
        f"位元平面 zlib 在三篇文章的 {original:,} bytes 增至 {planes:,} bytes。還原張量與三題完整生成結果完全相同，最後沿用分欄 zlib。","",
        f"本輪 Slurm 累計 {ledger['gpu_hours']:.3f} H200 GPU-hours，包含失敗、重新排程及隔離驗證。未在本地訓練，用的是作者預訓練 checkpoint。各 Job ID、配置、時間及日誌路徑見 [Slurm ledger](slurm.json)。","",
        "## 階段判定","",
        "24 題 pilot 通過後，98 題開發驗證亦通過。10% original INT3 加 BF16 restoration 的訓練外收益在 98 題達 +18.03 個百分點（相對相同選位規則和總額度的 10% INT3 對照）。同題 INT3 保留了 restoration 的收益，沒有啟動量化感知 fine-tuning。15% 的 BF16 原文 eviction-only 對照在 pilot 比同樣選位的 INT3 低 9.23 個百分點，未觸發針對原文反量化誤差的 neural residual 訓練。",""]
w=stages["validation"][primary]
local= ("通過 40× / 97% 的數值目標" if w["ratio"]>=40 and w["perf"]>=97 else
        "通過 35× / 95% 的數值目標" if w["ratio"]>=35 and w["perf"]>=95 else "低於本輪最終數值門檻")
lines += [f"凍結的 BF16-restoration 主候選合併驗證{local}。外部 checkpoint 的 CC BY-NC 4.0 授權適用性、合成 KV 的競賽認定，以及 RTX 5090 的實際時間與記憶體均尚待確認。正式提交維持 No-Go，保留現有 plus3_fast 作為合法候選。正式隱藏集成績未知。","",
          "逐題、逐任務、配對區間與配置 SHA-256 收在 [200 題完整結果](validation/report.md) 同目錄。另見 [24 題所有配置](refine/report.md)、[98 題完整結果](development/report.md)、[Pareto 圖](pareto.pdf)、[嚴格驗證與歷史基準檢查](audit.json) 及 [重現步驟](../README.md)。"]
(R/"decision.md").write_text("\n".join(lines)+"\n")
