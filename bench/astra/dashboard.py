"""Render an offline acceptance report from pooled.py and prompt.py summaries.

python dashboard.py PATH_TO_POOLED_JSON PATH_TO_PROMPT_JSON OUTPUT_HTML
"""

import argparse
import json
from pathlib import Path


BASE = "v13_r180"
SETS = (("lb", "LongBench"), ("quality", "QuALITY"), ("ruler", "RULER"))
EXCLUSIONS = (
    ("excluding_trec", "排除 TREC"),
    ("excluding_paragraph", "排除段落檢索"),
    ("excluding_niah", "排除 NIAH"),
    ("excluding_retrieval", "排除簡易檢索"),
    ("excluding_both", "排除 TREC 及簡易檢索"),
)
SUBSETS = (
    ("regress", "QuALITY 及 RULER"),
    ("lb_non_trec", "LongBench 除 TREC"),
    ("quality_hard", "QuALITY 困難題"),
    ("ruler_non_niah", "RULER 除 NIAH"),
)


def _cost(row, delayed):
    if delayed:
        return [row["time_p95"], row["time_max"], row["over60"], row["peak_gib"]]
    return [row["p95_seconds"], row["max_seconds"], row["over60"], row["peak_bytes"] / 2**30]


def _data(pooled, prompt):
    """Allow only labelled group totals. Neither IDs nor shard records are embedded."""
    if pooled["mode"] != "delayed" or prompt["protocol"] != "complete_chat_replay_n_minus_1":
        raise ValueError("Unexpected prompt timing or replay protocol")
    rows = pooled["all"]["candidates"]
    names = [BASE] + [name for name in rows if name != BASE]

    def group(label, section):
        records = []
        for name in names:
            row = section["candidates"][name]
            records.append(dict(
                score=row["score"], raw=row["raw"], size=row["size"],
                kept=row["retained"], correct=row["correct"],
                ci=row.get("delta_ci95"),
            ))
        return dict(label=label, n=section["questions"], packets=section["packets"],
                    bf16=section["bf16"], rows=records)

    def groups(tab):
        return [group(label, pooled[key]) for key, label in tab if key in pooled]

    total = group("全部", pooled["all"])
    parts = [group(label, pooled[key]) for key, label in SETS]
    for key in ("n", "packets"):
        if sum(part[key] for part in parts) != total[key]:
            raise ValueError("Overlapping or incomplete pooled groups")
    for i, record in enumerate(total["rows"]):
        for key in ("raw", "size"):
            if sum(part["rows"][i][key] for part in parts) != record[key]:
                raise ValueError("Packet totals do not match " + names[i])

    def priority(i):
        row = rows[names[i]]
        perf = row["performance"]
        ok = perf >= 95 and row["delta_pp"] >= -0.2 and row["score"] >= .998*rows[BASE]["score"]
        return ok, row["ratio"] if ok else perf, perf

    selected = max(range(1, len(names)), key=priority, default=0)
    tabs = {
        "排除題型": [total] + groups(EXCLUSIONS),
        "資料集": parts + groups(SUBSETS),
        "前綴長度": [group(label, s) for label, s in sorted(
            pooled.get("by_length", {}).items(), key=lambda item: int(item[0].split("-")[0]))],
        "各項任務": [group(label, s) for label, s in sorted(pooled.get("by_task", {}).items())],
    }
    full = prompt["all"]
    full_names = [BASE] + [name for name in full if name != BASE]
    metrics = {"lb": "LongBench 原評分", "exact": "精確匹配", "contains": "字串包含",
               "f1": "Token F1", "normalized": "正規化匹配"}
    metrics = {key: label for key, label in metrics.items() if key in full[BASE]}

    def full_group(label, scores):
        records = []
        for name in full_names:
            row = scores[name]
            records.append(dict(
                raw=row["raw"], size=row["size"],
                scores={k: {f: row[k][f] for f in ("score", "bf16", "retained", "bf16_correct")}
                        for k in metrics},
            ))
        return dict(label=label, n=scores[BASE]["n"], rows=records)

    windows = {"short_eos": "16 步內結束", "over16": "超過 16 步或達步數上限",
               "censored": "未達 16 步即截斷"}
    full_groups = [full_group("全部", full)]
    full_groups += [full_group("BF16 " + label, prompt["by_bf16_window"][key])
                    for key, label in windows.items() if key in prompt.get("by_bf16_window", {})]
    return dict(
        tag=pooled["tag"], names=names, selected=selected, total=total, parts=parts,
        tabs={k: v for k, v in tabs.items() if v}, draws=pooled.get("draws"),
        cost=[_cost(rows[name], True) for name in names],
        full=dict(tag=prompt["tag"], split=prompt["split"], primary=prompt["primary"],
                  names=full_names, groups=full_groups, metrics=metrics,
                  cost=[_cost(full[name], False) for name in full_names]),
    )


def render(pooled_dict, prompt_dict):
    """Return the complete standalone page as a Unicode string."""
    data = json.dumps(_data(pooled_dict, prompt_dict), ensure_ascii=False, allow_nan=False,
                      separators=(",", ":"))
    return _HTML.replace("__SUMMARY__", data.replace("<", r"\u003c"))


_HTML = r"""<!doctype html>
<html lang="zh-Hant">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<meta http-equiv="Content-Security-Policy" content="default-src 'none'; style-src 'unsafe-inline'; script-src 'unsafe-inline'; base-uri 'none'; form-action 'none'">
<title>Qwen3-8B · KV 壓縮驗收</title>
<style>
:root{--ink:#172e34;--muted:#536669;--rule:#d7dfdb;--accent:#006858;--mint:#dcf1e8;
 --gold:#825219;--sand:#faedd7;--paper:#fffefa;--bg:#f3f5f1;--radius:17px}
*{box-sizing:border-box}
body{margin:0;background:var(--bg);color:var(--ink);font:15px/1.6 system-ui,"PingFang TC","Microsoft JhengHei",sans-serif;
 font-variant-numeric:tabular-nums;overflow-wrap:anywhere}
main,header,footer{max-width:1160px;width:92%;margin:auto}
header,.line,nav,.meterline,.tools,.smallhead{display:flex;align-items:center;gap:12px;flex-wrap:wrap}
header,.line,.meterline,.smallhead{justify-content:space-between}
header{padding:20px 0;border-bottom:1px solid var(--rule);font-weight:650}
header b{display:inline-flex;align-items:center;gap:11px}
header b:before{content:"";width:26px;height:6px;background:#006858;border-radius:2px;
 box-shadow:0 -8px #409684,0 8px #113d42}
nav{gap:22px}a{color:var(--accent);font-size:14px;text-underline-offset:5px}
nav a{text-decoration:none}nav a:hover{text-decoration:underline}
section{margin-top:32px;scroll-margin-top:20px}
small,.note,footer{font-size:13px;color:var(--muted)}
h1,h2,h3,p{margin:0}h1{font-size:clamp(26px,4vw,36px);line-height:1.25}h2{font-size:22px}
h3{font-size:16px}p{margin:5px 0 15px;color:var(--muted)}.note{margin:10px 0 0}
.tag{display:inline-block;letter-spacing:.1em;font-size:12px;color:var(--accent);font-weight:750;margin-bottom:5px}
.grid{display:grid;grid-template-columns:minmax(0,1.85fr) minmax(302px,1fr);gap:14px}
.box,.hero,details{border-radius:var(--radius);padding:22px;border:1px solid var(--rule);min-width:0;background:var(--paper)}
.hero{background:var(--ink);color:#fff;border-color:var(--ink);display:flex;flex-direction:column;justify-content:space-between}
.hero small,.hero .note{color:#c7d7d4}
.tiles{display:grid;grid-template-columns:repeat(3,1fr);margin:26px 0 18px;gap:8px}
.tile strong{font-size:clamp(24px,3.2vw,40px);display:block;letter-spacing:-.04em;line-height:1.45;white-space:nowrap}
.tile strong span{font-size:.57em;letter-spacing:0;margin-left:2px}
.stamp{display:inline-block;padding:3px 8px;border-radius:6px;font-size:12px;font-weight:700}
.good{color:var(--accent);background:var(--mint)}
.watch{color:var(--gold);background:var(--sand)}
.none{color:var(--muted);background:#ebefec}
.hero .good{color:#a4f3d5;background:#1d4f4c}.hero .watch{color:#ffdaa3;background:#544532}
.totals{border-top:1px solid #446064;padding-top:12px;display:flex;gap:5px 24px;flex-wrap:wrap;font-size:14px}
.totals small{display:block}
select,button,input{font:inherit;accent-color:var(--accent);cursor:pointer;max-width:100%}
button,select{border:1px solid #b4c6c2;border-radius:9px;background:var(--paper);color:var(--ink);
 padding:6px 10px;font-size:14px;min-height:36px}
select{font-weight:600}.hero select{border-color:#6c928e;background:#27484c;color:white}
button:hover{background:var(--mint)}:focus-visible{outline:3px solid #b67d32;outline-offset:3px}
.meterline{gap:4px;margin-top:10px;font-weight:650;font-size:14px}
.meterline small{font-weight:400;margin-left:5px}
output{color:var(--accent)}input[type=range]{display:block;width:100%;margin:1px 0 0;height:23px}
.mix{height:8px;display:flex;overflow:hidden;border-radius:8px;margin-top:15px;background:#e4eae8}
.mix i:nth-child(1){background:#347c72}.mix i:nth-child(2){background:#dfa94b}.mix i:nth-child(3){background:#5174a2}
.legend{display:flex;justify-content:space-between;gap:6px;margin-top:7px;flex-wrap:wrap}
.legend span{font-size:12px;font-weight:650}
.legend span:nth-child(1){color:#23675f}.legend span:nth-child(2){color:#855a12}.legend span:nth-child(3){color:#41628c}
.tables{border:1px solid var(--rule);border-radius:var(--radius);background:var(--paper);overflow:hidden}
table{border-collapse:collapse;width:100%;font-size:14px;line-height:1.45}
th,td{padding:13px 12px;text-align:right;border-bottom:1px solid #e2e7e4;vertical-align:middle}
th{color:var(--muted);font-size:13px;font-weight:600;background:#e9efeb}
th:first-child,td:first-child{text-align:left;padding-left:18px}td:last-child,th:last-child{padding-right:18px}
tr:last-child td{border-bottom:0}td:first-child{font-weight:650;max-width:208px}
td small{display:block;font-size:12px;margin-top:3px}tr.active td{background:#ecf6f1}
.pick{color:var(--accent);font-weight:650;padding:0;border:0;background:transparent;text-align:left;min-height:30px;
 text-decoration:underline;text-underline-offset:4px;overflow-wrap:anywhere}
td .stamp{font-size:13px;white-space:nowrap}
.tools{gap:10px}.tools label{color:var(--muted);font-size:14px;max-width:100%}
.tools select{display:block;margin-top:2px}
details{margin-top:20px;padding:13px 18px}summary{font-weight:650;cursor:pointer}details h3{margin:16px 0 8px}
footer{border-top:1px solid var(--rule);margin-top:30px;padding:18px 0 35px}
@media(max-width:980px){.grid{grid-template-columns:1fr}.sliders{display:grid;grid-template-columns:repeat(3,1fr);gap:22px}
 .tile strong{font-size:36px}th,td{padding:11px 8px}}
@media(max-width:880px){
 section{margin-top:26px}.sliders{display:block}.box,.hero{padding:17px}header{gap:10px}nav{gap:14px}
 .tile strong{font-size:clamp(20px,5.85vw,33px)}.tile small{font-size:12px}.tile .stamp{padding:3px 5px;font-size:11px}
 .tables{background:transparent;border:0;border-radius:0}table,tbody{display:block}
 thead{position:absolute;height:1px;width:1px;clip-path:inset(50%);overflow:hidden}
 tbody tr{display:grid;grid-template-columns:repeat(2,minmax(0,1fr));background:var(--paper);padding:12px;
  border:1px solid var(--rule);border-radius:12px;gap:10px;margin-bottom:8px}
 tbody tr.active{background:#ecf6f1;border-color:#74aa9a}
 td,td:first-child,td:last-child{display:block;text-align:left;padding:0;border:0;max-width:none}
 td:first-child{grid-column:1/-1;padding-bottom:5px;border-bottom:1px solid var(--rule)}
 td:not(:first-child):before{content:attr(data-title);display:block;font-size:12px;color:var(--muted);margin-bottom:2px}
 td small{font-size:11px}details{padding:12px}.totals{font-size:13px}
}
@media(max-width:520px){.tiles{display:block;margin:14px 0}.tile{display:flex;align-items:center;gap:6px;
 justify-content:space-between;padding:5px 0}.tile small{width:65px}.tile .stamp{min-width:89px;text-align:center}
 .tile strong{font-size:23px}.hero select{width:100%}.tools{display:block;width:100%}.tools select{margin-bottom:6px;width:100%}}
@media(max-width:375px){.tile strong{font-size:20px}.tile small{width:66px;font-size:11px}
 .tile .stamp{min-width:80px;font-size:10px}.hero{padding:13px}}
@media print{header nav,button#reset,input{display:none}.hero,.stamp{print-color-adjust:exact}
 tr,.hero,.box{break-inside:avoid}section{margin-top:18px}}
</style>
</head>
<body>
<header>
  <b>Qwen3-8B · KV 壓縮驗收</b>
  <nav aria-label="頁面導覽"><a href="#delayed">延後提問</a><a href="#stress">敏感度</a>
    <a href="#full">完整提問</a><a href="#cost">耗時與顯存</a></nav>
</header>
<main>
<noscript>請啟用 JavaScript 以在本機計算加權結果。頁面不需要連線。</noscript>
<section id="delayed">
  <span class="tag" id="scope"></span>
  <h1>延後提問</h1>
  <p>先壓縮文章，還原後才輸入問題。以相同切點與解碼流程的 BF16 計分，對照版本為 v13_r180。</p>
  <div class="grid">
    <div class="hero">
      <div class="line"><label for="candidate">目前版本</label><select id="candidate"></select></div>
      <div id="result" aria-live="polite" aria-atomic="true"></div>
      <p class="note" id="hint"></p>
    </div>
    <div class="box">
      <div class="smallhead"><h3>資料集倍率</h3><button type="button" id="reset">恢復原權重</button></div>
      <div class="sliders" id="sliders"></div>
      <div class="mix" id="mix" aria-hidden="true"></div>
      <div class="legend" id="legend"></div>
      <p class="note">色帶為 BF16 得分占比。每篇 QuALITY 文章的四題共用一份封包。</p>
    </div>
  </div>
</section>
<section>
  <div class="line"><h2>同一組權重下的版本比較</h2><small id="mode"></small></div>
  <p>點選版本可查看分組結果。三項門檻分別為 Performance ≥ 95%、較 v13 的降幅同時不超過 0.2 個百分點與相對 0.2%、壓縮率取至小數點後兩位再比較 &gt; 387.68×。</p>
  <div class="tables" id="comparison"></div>
  <p class="note">每組的得分與封包位元組分別乘上倍率後加總。Performance 為版本總分除以 BF16 總分，壓縮率為原始總位元組除以序列化總位元組。滿分保留率僅考慮 BF16 得滿分的題目。pp 表示百分點。</p>
  <p class="note">開啟時優先顯示原始權重下達兩項品質門檻且壓縮率最高的候選。若皆未達，則顯示 Performance 最高的候選。調整倍率會保留選定版本。</p>
</section>
<section id="stress">
  <div class="line"><div><span class="tag">延後提問 · 原始權重</span><h2>分組敏感度</h2></div>
    <div class="tools"><label>版本<select id="stressName"></select></label>
      <label>查看分組<select id="tab"></select></label></div></div>
  <p id="explain"></p>
  <div class="tables" id="sensitivity"></div>
  <p class="note" id="interval"></p>
</section>
<section id="full">
  <div class="line"><div><span class="tag" id="fullScope"></span><h2>完整提問</h2></div>
    <div class="tools"><label>回答長度分組<select id="window"></select></label>
      <label>評分方式<select id="metric"></select></label></div></div>
  <p>壓縮前已讀取完整問題。BF16 與各版本都裁去最後一個位置的 KV 與遮罩，再於原位置重播最後一個 token，產生首個答案 token。此處使用獨立分母，不併入延後提問。</p>
  <div class="tables" id="complete"></div>
  <p class="note">回答長度依 BF16 解碼步數分組。達 16 步仍未結束的截斷回答也列入長答組。切換評分方式會重算相對表現和滿分保留率。</p>
</section>
<section id="cost">
  <h2>耗時與顯存</h2>
  <p>H200 的整組實測包含每題的完整流程。多個壓縮器同時載入，單題時間不含初始化。RTX 5090 的單題 60 秒與總時限仍須另行驗證。</p>
  <details>
    <summary>查看兩種提問流程的 H200 實測</summary>
    <h3>延後提問</h3><div id="costDelay" class="tables"></div>
    <h3>完整提問</h3><div id="costFull" class="tables"></div>
  </details>
</section>
</main>
<footer>本地固定回歸資料曾反覆用於挑選版本。差距依未捨入的分數同時檢查兩種容差，387.68× 是指定對照倍率。上述點估計無法確認官方題型分布、解碼流程或通過率。
  <div id="sources"></div>
</footer>
<script id="summary" type="application/json">__SUMMARY__</script>
<script>
"use strict";
const el = id => document.getElementById(id);
const data = JSON.parse(el("summary").textContent);
const full = data.full;
const escapeText = text => String(text).replaceAll("&","&amp;").replaceAll("<","&lt;").replaceAll(">","&gt;");
const fmt = (v, digits=2) => Number.isFinite(v) ? v.toFixed(digits) : "無分母";
const pct = v => Number.isFinite(v) ? fmt(v) + "%" : "無分母";
const rate = v => Number.isFinite(v) ? fmt(v) + "×" : "無分母";
const signed = v => Number.isFinite(v) ? (v>0 ? "+" : "") + fmt(v,3) : "無分母";
const amount = v => v.toLocaleString("en-US",{maximumFractionDigits:1});
const share = (v,total) => total ? v * 100 / total : null;
const gates = [v => v>=95, (v,p) => v>=-0.2 && v>=-0.002*(p-v), v => Number(v.toFixed(2))>387.68];
const markers = ["≥ 95%","兩種容差","&gt; 387.68×"];
const displays = [pct,signed,rate];
function flag(value,i,hero=false,perf=null){
  const defined = Number.isFinite(value);
  const pass = defined && gates[i](value,perf);
  const state = !defined ? "無法判定" : pass ? "達標" : "未達";
  const fill = !defined ? "none" : pass ? "good" : "watch";
  const label = hero ? state+" "+markers[i] : displays[i](value);
  return '<span class="stamp '+fill+'" title="'+state+' '+markers[i]+'">'+label+'</span>';
}
function metrics(group,i){
  const row=group.rows[i];
  return [share(row.score,group.bf16), share(row.score-group.rows[0].score,group.bf16),
          row.size ? row.raw / row.size : null];
}
function weighted(weights){
  if(weights.every(w=>w===1)) return data.total;
  const sum = get => data.parts.reduce((s,p,j)=>s+get(p)*weights[j],0);
  const rows = data.names.map((_,i)=>{
    const row={};
    for(const key of ["score","raw","size","kept","correct"]) row[key]=sum(p=>p.rows[i][key]);
    return row;
  });
  return {bf16:sum(p=>p.bf16),rows};
}
function options(id,labels){
  el(id).innerHTML=labels.map((label,i)=>'<option value="'+i+'">'+escapeText(label)+'</option>').join("");
}
function table(id,title,head,rows){
  const columns=head.map(label=>'<th scope="col">'+label+'</th>').join("");
  const body=rows.map(({cells,active})=>'<tr'+(active?' class="active"':'')+'>'+
    cells.map((cell,i)=>'<td data-title="'+head[i]+'">'+cell+'</td>').join("")+'</tr>').join("");
  el(id).innerHTML='<table aria-label="'+title+'"><thead><tr>'+columns+'</tr></thead><tbody>'+body+'</tbody></table>';
}
function comparison(){
  const weights=data.parts.map((p,i)=>Number(el("w"+i).value)/10);
  const g=weighted(weights);
  const i=Number(el("candidate").value);
  const row=g.rows[i];
  const original=g===data.total;
  const active=weights.some(w=>w!==0);
  const values=metrics(g,i);
  const labels=["Performance","與 v13 差距","壓縮率"];
  const units=["%","pp","×"];
  const tiles=values.map((v,k)=>{
    const text=Number.isFinite(v) ? (k===1?signed(v):fmt(v))+'<span>'+units[k]+'</span>' : "無分母";
    return '<div class="tile"><small>'+labels[k]+'</small><strong>'+text+'</strong>'+flag(v,k,true,values[0])+'</div>';
  });
  el("result").innerHTML='<div class="tiles">'+tiles.join("")+'</div><div class="totals">'+
    '<div><small>得分 ／ BF16</small>'+fmt(row.score,4)+' / '+fmt(g.bf16,4)+'</div>'+
    '<div><small>原始 ／ 序列化位元組</small>'+amount(row.raw)+' / '+amount(row.size)+'</div></div>';
  el("hint").textContent=active ? "v13_r180 同權重下為 "+pct(metrics(g,0)[0])+"，壓縮率 "+rate(metrics(g,0)[2])+"。" :
    "請將至少一組的倍率調高，或恢復原權重。";
  el("mode").textContent=original ? "原始合計" : "自訂倍率試算";
  const fractions=data.parts.map((p,j)=>share(p.bf16*weights[j],g.bf16));
  el("mix").innerHTML=fractions.map(v=>'<i style="width:'+(v||0)+'%"></i>').join("");
  el("legend").innerHTML=fractions.map((v,j)=>'<span>'+["LB","QuALITY","RULER"][j]+' '+pct(v)+'</span>').join("");
  weights.forEach((w,j)=>{
    el("val"+j).textContent=fmt(w,1)+"×";
    el("w"+j).setAttribute("aria-valuetext",fmt(w,1)+" 倍");
  });
  table("comparison","延後提問版本比較",["版本","得分","Performance","與 v13 差距 (pp)","壓縮率","滿分保留率","三項門檻"],
    data.names.map((name,j)=>{
      const m=metrics(g,j), r=g.rows[j];
      const passed=m.filter((v,k)=>Number.isFinite(v)&&gates[k](v,m[0])).length;
      const btn='<button type="button" class="pick" data-row="'+j+'" aria-pressed="'+(i===j)+'">'+escapeText(name)+'</button>';
      return {active:i===j,cells:[btn,fmt(r.score,3),...m.map((v,k)=>flag(v,k,false,m[0])),pct(share(r.kept,r.correct)),
        m.every(Number.isFinite)?passed+" / 3":"無法判定"]};
    }));
}
function sensitivity(){
  const i=Number(el("candidate").value);
  const label=Object.keys(data.tabs)[Number(el("tab").value)];
  const notes={
    "排除題型":"每列從全部題目獨立排除，再重算 BF16 分母。簡易檢索涵蓋英文段落檢索和 RULER 的所有 NIAH 任務。",
    "資料集":"LongBench 依任務計分，QuALITY 要求單一正確選項字母，RULER 可部分給分。部分分組互相重疊。",
    "前綴長度":"依壓縮時的前綴 token 數分組。各組題型組成不同，無法單獨歸因於長度。",
    "各項任務":"BF16 得分為零時，僅能比較原始得分及壓縮率。各任務的樣本量不同。"
  };
  el("explain").textContent=notes[label];
  table("sensitivity","原始權重下的分組敏感度",["範圍","題數 ／ 封包","得分 ／ BF16","Performance","與 v13 差距 (pp)","壓縮率","滿分保留"],
    data.tabs[label].map(g=>{
      const r=g.rows[i], m=metrics(g,i);
      const ci=g.bf16 && r.ci && r.ci.every(Number.isFinite) ? '<small>['+r.ci.map(v=>fmt(v)).join(", ")+']</small>' : "";
      const score=fmt(r.score,3)+" / "+fmt(g.bf16,3)+"<small>較 v13 "+signed(r.score-g.rows[0].score)+" 分</small>";
      return {cells:[escapeText(g.label),g.n+" / "+g.packets,score,
        flag(m[0],0),flag(m[1],1,false,m[0])+ci,flag(m[2],2),r.kept+" / "+r.correct]};
    }));
}
function complete(){
  const metric=Object.keys(full.metrics)[Number(el("metric").value)];
  const group=full.groups[Number(el("window").value)];
  const g={bf16:group.rows[0].scores[metric].bf16,
           rows:group.rows.map(row=>({...row,...row.scores[metric]}))};
  table("complete","完整提問獨立結果",["版本","題數","得分 ／ BF16","Performance","與 v13 差距 (pp)","壓縮率","滿分保留率"],
    full.names.map((name,i)=>{
      const r=g.rows[i];
      return {cells:[escapeText(name),group.n,fmt(r.score,3)+" / "+fmt(g.bf16,3),
        ...metrics(g,i).map((v,k,m)=>flag(v,k,false,m[0])),pct(share(r.retained,r.bf16_correct))]};
    }));
}
function costs(id,label,source){
  table(id,label,["版本","P95 秒","最長秒數","超過 60 秒題數","峰值 GiB"],
    source.names.map((name,i)=>{
      const [p95,max,over,peak]=source.cost[i];
      return {cells:[escapeText(name),fmt(p95),fmt(max),over,fmt(peak)]};
    }));
}
function selectCandidate(i){
  el("candidate").value=el("stressName").value=String(i);
  comparison();
  sensitivity();
}
el("scope").textContent="本地回歸 · "+data.total.n+" 題 · "+data.total.packets+" 份封包";
el("fullScope").textContent=(full.split==="lb" ? "英文 LongBench" : full.split)+" · "+full.groups[0].n+" 題 · 獨立計分";
el("sources").textContent="彙總來源　延後提問 "+data.tag+"　／　完整提問 "+full.tag;
el("interval").textContent=data.draws ? "方括號為與 v13 差值的 95% 區間。按資料集與任務分層，配對重抽文章 "+
  amount(data.draws)+" 次。區間未校正反覆選型或多重比較，僅適用於原始權重。" : "";
el("sliders").innerHTML=data.parts.map((p,i)=>
  '<div><div class="meterline"><label for="w'+i+'">'+escapeText(p.label)+'<small>'+p.n+' 題</small></label>'+
  '<output id="val'+i+'" for="w'+i+'"></output></div>'+
  '<input type="range" min="0" max="30" step="1" value="10" id="w'+i+'"></div>').join("");
options("candidate",data.names);
options("stressName",data.names);
options("tab",Object.keys(data.tabs));
options("metric",Object.values(full.metrics));
options("window",full.groups.map(g=>g.label+" · "+g.n+" 題"));
el("metric").value=String(Object.keys(full.metrics).indexOf(full.primary));
el("sliders").addEventListener("input",comparison);
el("reset").onclick=()=>{data.parts.forEach((p,j)=>el("w"+j).value="10");comparison()};
el("candidate").onchange=el("stressName").onchange=e=>selectCandidate(e.target.value);
el("tab").onchange=sensitivity;
el("window").onchange=el("metric").onchange=complete;
el("comparison").onclick=e=>{
  const btn=e.target.closest("button[data-row]");
  if(btn){
    selectCandidate(btn.dataset.row);
    el("comparison").querySelectorAll("button")[Number(btn.dataset.row)].focus({preventScroll:true});
  }
};
selectCandidate(data.selected);
complete();
costs("costDelay","延後提問 H200 實測",data);
costs("costFull","完整提問 H200 實測",full);
</script>
</body>
</html>
"""


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("pooled_json", type=Path)
    parser.add_argument("prompt_json", type=Path)
    parser.add_argument("output_html", type=Path)
    args = parser.parse_args()
    html = render(json.loads(args.pooled_json.read_text(encoding="utf-8")),
                  json.loads(args.prompt_json.read_text(encoding="utf-8")))
    args.output_html.write_text(html, encoding="utf-8")


if __name__ == "__main__":
    main()
