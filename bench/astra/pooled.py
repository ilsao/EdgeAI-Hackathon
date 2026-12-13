"""Paired delayed-question report for 156 English LB + 340 QuALITY + 128 RULER.

Called by the resident stats worker. The lb and reg lists name formal runs,
not pre-aggregated reports. Keep the first timing for a repeated candidate
and require the same scores, codec hashes, packet counts and bytes.
"""

from collections import defaultdict
import hashlib
import math
from pathlib import Path
import re

import numpy as np

from config import BENCH, DATA, FILES, read, save, sha
from dispatch import POOL
import regress


V13 = "v13_r180"
BF = "matched"
LB_PLAN = BENCH / "v13/results/lb-plan.json"
LB_SHA = "1ebefc12e6d24c6b5aa0054ad4ccf50c6be9d5ec754d3c947a9f953a084ef2f3"
PHASES = ("pre", "compress", "dump", "load", "restore", "decode")
SEED = 180395
DRAWS = 10_000
TARGET_RATIO = 387.68
ROOT = POOL / "results"
# Allow auditing the original runs even if the runner has been edited since.
ORIGINAL = {
    "lb": "e762494a67c88a4736f391a8c4f836f0654b07f6395f55099c0de8dcaf553ac1",
    "regress": "efa32ca25ee0135a36233ae9da59fa8c7be3bd103ed813ed687fdee03b12c04f",
}


def check(condition, *context):
    if not condition:
        raise ValueError("pooled audit failed " + " ".join(map(str, context)))


def plans():
    """Recheck the two published plans, token files, and English references."""
    check(sha(LB_PLAN) == LB_SHA, LB_PLAN)
    lb = read(LB_PLAN)
    for filename, digest in lb["source"].items():
        check(sha(BENCH / "v13" / filename) == digest, filename)
    rows = lb["rows"]
    check(len(rows) == len({r["id"] for r in rows}) == 156, "LongBench count")
    for r in rows:
        path = DATA / "dx-lb" / r["id"]
        tokens = path.with_suffix(".ids").read_bytes()
        check(4096 <= r["cut"] < r["n"] <= 16000 and len(tokens) == 4*r["n"]
              and hashlib.sha256(tokens).hexdigest() == r["sha"]
              and hashlib.sha256(tokens[:4*r["cut"]]).hexdigest() == r["prefix"]
              and sha(path.with_suffix(".refs")) == r["refs"], "LongBench inputs", r["id"])
    _, groups = regress.plan()
    for items in groups.values():
        regress.token_bytes(items[0], True)
        for r in items:
            regress.token_bytes(r, False)
    return {"lb": (LB_SHA, rows), "regress": (regress.DIGEST, [r for g in groups.values() for r in g])}


def locks(names):
    check(isinstance(names, list) and V13 in names and len(names) == len(set(names))
          and all(n.isidentifier() and n not in (BF, "full") for n in names), "names")
    files = {}
    for n in names:
        folder = FILES / n
        check((folder / "compress.py").stat().st_size <= 2**20
              and (folder / "assets.pt").stat().st_size <= 100 * 2**20, n, "file limit")
        files[n] = {f: sha(folder / f) for f in ("compress.py", "assets.pt")}
    check(files[V13] == read(BENCH / "v13/v13_r180.json"), V13, "identity")
    return files


def check_packets(shard, refs, names):
    """Every shared packet must cover precisely the questions of its article."""
    packets = {p["doc"]: p for p in shard["packets"]}
    docs = defaultdict(set)
    for r in refs.values():
        docs[r["doc"]].add(r["id"])
    check(len(packets) == len(shard["packets"]) and packets.keys() == docs.keys(), "packets")
    for doc, p in packets.items():
        check(sorted(p["questions"]) == sorted(docs[doc]) and set(p["cost"]) == names,
              "shared questions", doc)
        for name, c in p["cost"].items():
            check(re.fullmatch("[a-f0-9]{64}", c["sha256"]), "packet digest", doc, name)
    for r in shard["rows"]:
        ref = refs[r["id"]]
        check(all(r[k] == ref[k] for k in ("doc", "cut", "length", "task", "bucket",
                                           "prefix_sha256", "suffix_sha256")), "row", r["id"])
        p = packets[r["doc"]]
        check(r["kind"] == p["kind"] == ("ruler" if ref["bucket"] else "quality")
              and r["prefix_sha256"] == p["prefix_sha256"] and r["cut"] == p["cut"],
              "article", r["doc"])
        for name, cost in p["cost"].items():
            check(all(r["cost"][name][k] == v for k, v in cost.items()),
                  "shared packet cost", name, r["id"])


def add_result(item, r, ref, lb, names, expect):
    key = r["id"]
    check(r["cut"] == ref["cut"] and r["kind"] == item["kind"] and set(r["cost"]) == names,
          "cut, task or names", key)
    check(set(r["scores"]) == expect, "missing scores", key)
    if not lb and item["kind"] == "quality":
        check(r["hard"] in (0, 1) and item.setdefault("hard", r["hard"]) == r["hard"], key, "hard")
    metric = "lb" if lb else "score"
    for name, result in r["scores"].items():
        check(0 <= result[metric] <= 1 and (BF not in expect or result.get("agreement") in (0, 1)),
              "score", key, name)
        prior = item["scores"].setdefault(name, {})
        for k, value in result.items():
            check(prior.setdefault(k, value) == value, "inconsistent repeated score", key, name, k)
    for name, c in r["cost"].items():
        check(c["raw"] == 147456 * r["cut"] and 0 < c["size"] <= 2*c["raw"]
              and 0 < c["visible"] <= 288 * r["cut"], "packet", key, name)
        check(all(math.isfinite(c[k]) and c[k] >= 0 for k in PHASES)
              and min(c["encode_peak"], c["decode_peak"]) > 0, "timing", key, name)
        if lb:
            check(c["forced_tokens"] == ref["n"] - r["cut"] and c["additional_steps"] >= 0
                  and math.isclose(c["decode"], c["question_seconds"] + c["continuation_seconds"],
                                   abs_tol=1e-5), "suffix", key, name)
        old = item["cost"].setdefault(name, c)
        check(all(old[k] == c[k] for k in ("raw", "size", "visible")), "repeat packet", key, name)


def collect(split, tags, plan, files):
    """Join candidate runs by question ID only after checking common metadata."""
    check(isinstance(tags, list) and tags and len(set(tags)) == len(tags), split, "tags")
    lb = split == "lb"
    digest, rows = plan
    items = {}
    shards = defaultdict(dict)
    for ref in rows:
        key = ref["id"]
        shards[ref["rank" if lb else "shard"]][key] = ref
        kind = ref["task"] if lb else ("quality" if not ref["bucket"] else "ruler")
        items[key] = dict(id=key, doc=key if lb else ref["doc"], kind=kind,
                          task=ref["task"], cut=ref["cut"], metric="lb" if lb else "score",
                          group="lb" if lb else kind, scores={}, cost={})
    check(set(shards) == set(range(16)), split, "ranks")
    meta, seen = [], {}
    runner = Path(__file__).with_name("formal.py" if lb else "regress.py")
    allowed_sources = {ORIGINAL[split], sha(runner)}
    helpers = {} if lb else {f: sha(BENCH / f) for f in
                             ("common.py", "distill/continuation.py", "ruler/evaluate_ruler.py")}
    for tag in tags:
        check(re.fullmatch("[a-z0-9_]+", tag), "tag", tag)
        root = ROOT / tag
        spec = read(root / "run.json")
        check(spec["tag"] == tag and spec["split"] == split and spec["kind"] == "formal"
              and spec["parts"] == 16 and not spec.get("prompt") and bool(spec.get("regress")) != lb,
              tag, "expected delayed formal")
        names = set(spec["names"])
        check(len(names) == len(spec["names"]) and names.isdisjoint((BF, "full")), tag, "names")
        expected = names.copy()
        if not lb or spec.get("bf16", True):
            expected.add(BF)
            if lb and spec.get("full", True):
                expected.add("full")
        result = dict(tag=tag, run_sha256=sha(root / "run.json"), plan=digest, shards=[])
        check({p.stem for p in root.glob("*.json") if p.stem.isdecimal()}
              == {str(i) for i in range(16)}, tag, "shard coverage")
        for rank in range(16):
            path = root / f"{rank}.json"
            shard = read(path)
            refs = shards[rank]
            check(shard["part"] == rank and shard["plan"] == digest and shard["split"] == split
                  and shard["source"] in allowed_sources and set(shard["files"]) == names,
                  tag, rank, "manifest or runner")
            for k in ("source", "files"):
                check(result.setdefault(k, shard[k]) == shard[k], tag, rank, k)
            if meta:
                check(meta[0]["source"] == shard["source"], split, "different evaluator sources")
            check(sorted(r["id"] for r in shard["rows"]) == sorted(refs), tag, rank, "question IDs")
            if not lb:
                check(shard["mode"] == "delayed" and shard["tag"] == tag
                      and shard["helpers"] == helpers, tag, rank, "helpers")
                check_packets(shard, refs, names)
            for r in shard["rows"]:
                add_result(items[r["id"]], r, refs[r["id"]], lb, names, expected)
            result["shards"].append(dict(part=rank, job=shard["job"], host=shard["host"],
                                         sha256=sha(path)))
        for n, hashes in result["files"].items():
            check(seen.setdefault(n, hashes) == hashes, tag, n, "changed submission")
            if n in files:
                check(files[n] == hashes, tag, n, "disk identity")
        if helpers:
            result["helpers"] = helpers
        meta.append(result)
    check(files.keys() <= seen.keys(), split, "missing versions", sorted(files.keys() - seen.keys()))
    for item in items.values():
        check(BF in item["scores"] and item["scores"][BF]["agreement"] == 1,
              split, item["id"], "missing matched BF16")
    return list(items.values()), meta


def ratio(score, base):
    return 100 * score / base if base else None


def bootstrap(rows, names):
    """Sample within dataset/task, preserving question clusters and pairing.

    Question scores sum inside a document, packet sizes are not repeated.
    Every draw uses the same indices for BF16, v13 and all candidates.
    """
    rng = np.random.default_rng(SEED)
    strata = defaultdict(dict)
    for r in rows:
        items = strata[(r["group"], r["task"])]
        items.setdefault(r["doc"], []).append(r)
    totals = np.zeros((DRAWS, 2 + 2*len(names)), np.float64)
    for _, docs in sorted(strata.items()):
        blocks = []
        for _, questions in sorted(docs.items()):
            row = questions[0]
            scores = [math.fsum(r["scores"][n][r["metric"]] for r in questions)
                      for n in [BF, *names]]
            blocks.append([*scores, row["cost"][V13]["raw"],
                           *(row["cost"][n]["size"] for n in names)])
        # Equivalent to drawing len(blocks) cluster IDs with replacement.
        n = len(blocks)
        multiplicity = rng.multinomial(n, np.full(n, 1/n), size=DRAWS)
        totals += multiplicity @ np.asarray(blocks)
    valid = totals[:, 0] > 0
    perf = 100*totals[valid, 1:1+len(names)] / totals[valid, :1]
    delta = perf - perf[:, [names.index(V13)]]
    raw = 1+len(names)
    compression = totals[:, raw:raw+1] / totals[:, raw+1:]

    def ci(vector):
        return np.percentile(vector, [2.5, 97.5]).tolist() if len(vector) else None

    return int(valid.sum()), {
        n: dict(performance_ci95=ci(perf[:, i]), delta_ci95=ci(delta[:, i]),
                ratio_ci95=ci(compression[:, i]))
        for i, n in enumerate(names)
    }


def subset(rows, names):
    check(rows, "empty subset")
    docs = {r["doc"]: r for r in rows}
    draws, intervals = bootstrap(rows, names)
    def scores(name):
        return [r["scores"][name][r["metric"]] for r in rows]
    base, ref = scores(BF), scores(V13)
    total = math.fsum(base)
    out = dict(questions=len(rows), packets=len(docs), bf16=total, valid_draws=draws, candidates={})
    for name in names:
        pred = scores(name)
        score = math.fsum(pred)
        perf = ratio(score, total)
        delta = score - math.fsum(ref)
        packets = [r["cost"][name] for r in docs.values()]
        raw, size = (sum(c[k] for c in packets) for k in ("raw", "size"))
        rate = raw / size
        costs = [r["cost"][name] for r in rows]
        times = [math.fsum(c[k] for k in PHASES) for c in costs]
        slow = int(np.argmax(times))
        full = base.count(1)
        kept = sum(a == b == 1 for a, b in zip(pred, base))
        gains = [max(a-b, 0) for a, b in zip(pred, ref)]
        losses = [max(b-a, 0) for a, b in zip(pred, ref)]
        out["candidates"][name] = dict(
            score=score, performance=perf, delta=delta, delta_pp=ratio(delta, total),
            pass95=perf >= 95 if total else None, match_v13=delta >= 0 if total else None,
            within_0_2pp=ratio(delta,total)>=-.2 if total else None,
            within_0_2percent=score>=.998*math.fsum(ref) if total and math.fsum(ref)>0 else None,
            above_387_68=round(rate, 2) > TARGET_RATIO, **intervals[name],
            wins=sum(a>b for a, b in zip(pred, base)), losses=sum(a<b for a, b in zip(pred, base)),
            gains_v13=sum(x>0 for x in gains), losses_v13=sum(x>0 for x in losses),
            gained_score_v13=math.fsum(gains), lost_score_v13=math.fsum(losses),
            correct=full, retained=kept, retention=ratio(kept, full), perfect=pred.count(1),
            invalid=sum(r["scores"][name].get("invalid", False) for r in rows),
            agreement=(math.fsum(r["scores"][name]["agreement"] for r in rows)/len(rows)
                       if all("agreement" in r["scores"][name] for r in rows) else None),
            raw=raw, size=size, ratio=rate, min_ratio=min(c["raw"]/c["size"] for c in packets),
            peak_gib=max(max(c["encode_peak"], c["decode_peak"]) for c in costs)/2**30,
            time_mean=math.fsum(times)/len(times), time_p95=sorted(times)[math.ceil(.95*len(rows))-1],
            time_max=times[slow], over60=sum(t > 60 for t in times),
            slowest=dict(id=rows[slow]["id"], task=rows[slow]["task"], cut=rows[slow]["cut"],
                         **{k: v for k, v in costs[slow].items() if k in PHASES or k in
                            ("forced_tokens", "additional_steps", "question_seconds", "continuation_seconds")}),
            phase_mean={k: math.fsum(c[k] for c in costs)/len(costs) for k in PHASES},
        )
    return out



def render(out):
    names = list(out["files"])
    def num(x, sign=False):
        return "—" if x is None else (f"{x:+.2f}" if sign else f"{x:.2f}")
    def span(ci):
        return f"[{num(ci[0])}, {num(ci[1])}]" if ci else "—"
    def status(c):
        return "／".join({True:"是", False:"否", None:"—"}[c[k]] for k in ("pass95", "match_v13"))
    lines = [
        "# 延後提問的 624 題配對評估", "",
        "主指標採相同問題切點與解碼流程的 BF16。Performance 為各版原始得分總和除以 BF16 得分總和，再乘 100。"
        "英文 LongBench 採各任務評分函數，QuALITY 須整段回答為正確的單一選項字母，RULER 允許部分給分。",
        "",
        "| 測試 | 題數 | 版本 | 得分／BF16 | Performance %（95% 區間） | 較 v13 百分點（95% 區間） | 達 95／追平 v13 | 壓縮率 |",
        "|---|---:|---|---:|---:|---:|:---:|---:|",
    ]
    def score_rows(labels):
        for key, text in labels.items():
            s = out[key]
            for name in names:
                c = s["candidates"][name]
                lines.append(f"| {text} | {s['questions']} | `{name}` | {c['score']:.4f}／{s['bf16']:.4f} "
                             f"| {num(c['performance'])} {span(c['performance_ci95'])} "
                             f"| {num(c['delta_pp'], True)} {span(c['delta_ci95'])} "
                             f"| {status(c)} | {c['ratio']:.2f}× |")
    score_rows({"lb": "LongBench", "quality": "QuALITY", "ruler": "RULER", "all": "**合計**"})
    lines += [
        "", "## 題型敏感度", "",
        "簡易檢索涵蓋 LongBench 的英文段落檢索及 RULER 全部 NIAH 任務。以下各列獨立從 624 題扣除指定題目，"
        "並用保留題目的 BF16 總分重新計算。", "",
        "| 測試 | 題數 | 版本 | 得分／BF16 | Performance %（95% 區間） | 較 v13 百分點（95% 區間） | 達 95／追平 v13 | 壓縮率 |",
        "|---|---:|---|---:|---:|---:|:---:|---:|",
    ]
    score_rows({"excluding_trec": "扣 TREC", "excluding_paragraph": "扣段落檢索",
                "excluding_niah": "扣 NIAH", "excluding_retrieval": "扣簡易檢索",
                "excluding_both": "扣 TREC 和簡易檢索"})
    lines += [
        "", "## 得分變化", "",
        "保留題數的分母僅含 BF16 取得滿分的題目。增減題數與增減分均以同題的 v13 為對照，"
        "部分給分也計入。回答一致率比較與 BF16 解碼後的完整字串。", "",
        "| 版本 | 滿分保留 | 回答一致率 | 增／減題數 | 增／減分 | QuALITY 格式錯誤 |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for name, c in out["all"]["candidates"].items():
        agree = "—" if c["agreement"] is None else f"{100*c['agreement']:.2f}%"
        lines.append(f"| `{name}` | {c['retained']}/{c['correct']} | {agree} "
                     f"| {c['gains_v13']}／{c['losses_v13']} "
                     f"| {c['gained_score_v13']:.4f}／{c['lost_score_v13']:.4f} | {c['invalid']} |")
    lines += [
        "", "## 封包、單題秒數與顯存", "",
        "每個版本共 369 份封包。每篇 QuALITY 文章的四題共用一份封包，原始及序列化位元組各計一次。"
        "單題時間則逐題加回完整 prefill、壓縮、序列化、讀入、還原和解碼，不分攤共享成本。", "",
        "| 版本 | BF16 bytes | 封包 bytes | 壓縮率（95% 區間） | 平均秒 | P95 秒 | 最長秒 | 最長題型 | 超 60 秒題數 | 峰值 GiB |",
        "|---|---:|---:|---:|---:|---:|---:|---|---:|---:|",
    ]
    for name, c in out["all"]["candidates"].items():
        lines.append(f"| `{name}` | {c['raw']:,} | {c['size']:,} | {c['ratio']:.2f}× {span(c['ratio_ci95'])} "
                     f"| {c['time_mean']:.2f} | {c['time_p95']:.2f} | {c['time_max']:.2f} | {c['slowest']['task']} "
                     f"| {c['over60']} | {c['peak_gib']:.2f} |")
    lines += [
        "", "時間與 PyTorch 峰值配置量來自 H200。評估時同一程序持有多個壓縮器的固定參數，單題時間不含模型載入與初始化。"
        "此處無法驗證 RTX 5090 單題 60 秒及總時限。", "", "## 統計與查核範圍", "",
        f"* 依資料集及任務分層，在每層內按文章有放回抽樣 {DRAWS:,} 次，種子為 {SEED}。同一篇的所有問題與所有版本同步重抽。"
        "每次均重算總分比和總位元組比，列第 2.5 與 97.5 百分位。BF16 總分為零時該次不計 Performance 與差值。",
        "* 「追平」只表示表中的未取整點估計達到或超過 v13。區間未修正反覆選型與多重比較。這批固定回歸題不能推估官方通過率。"
        "超過 387.68× 也僅能與使用者提供的倍率對照。",
        "* 各次執行以固定題號、切點、分片、評分流程和提交檔 SHA-256 配對。重複出現的版本須得分與封包大小一致，"
        "耗時沿用指定清單中的第一次量測。各任務、長度組、雜湊、分片來源與最慢題明細見同目錄的 `summary.json`。",
    ]
    if "full_bf16" in out["lb"]:
        lines.append(f"* 英文 LongBench 逐 token 延後提問的 BF16 總分為 {out['lb']['bf16']:.4f}。"
                     f"一次讀完含問題全文的 BF16 為 {out['lb']['full_bf16']:.4f}，後者僅供查核。")
    return "\n".join(lines) + "\n"


def run(task, model, tok):
    check(task["parts"] == 1 and task["part"] == 0, "one reduction worker required")
    names = task["names"]
    files = locks(names)
    schemas = plans()
    lb, lb_info = collect("lb", task["lb"], schemas["lb"], files)
    reg, reg_info = collect("regress", task["reg"], schemas["regress"], files)
    rows = lb + reg
    check(len(rows) == len({r["id"] for r in rows}) == 624, "question coverage")
    check(len({r["doc"] for r in rows}) == 369, "packet coverage")
    quality = [r for r in reg if r["group"] == "quality"]
    ruler = [r for r in reg if r["group"] == "ruler"]
    check(len(quality) == 340 and len(ruler) == 128, "question groups")
    def retrieval(r):
        return r["task"] == "passage_retrieval_en" or r["task"].startswith("niah_")
    sets = dict(
        all=rows, lb=lb, quality=quality, ruler=ruler, regress=reg,
        excluding_trec=[r for r in rows if r["task"] != "trec"],
        excluding_paragraph=[r for r in rows if r["task"] != "passage_retrieval_en"],
        excluding_niah=[r for r in rows if not r["task"].startswith("niah_")],
        excluding_retrieval=[r for r in rows if not retrieval(r)],
        excluding_both=[r for r in rows if r["task"] != "trec" and not retrieval(r)],
        quality_hard=[r for r in quality if r["hard"]],
        ruler_non_niah=[r for r in ruler if not retrieval(r)],
        lb_non_trec=[r for r in lb if r["task"] != "trec"],
    )
    out = dict(tag=task["tag"], mode="delayed", files=files, source=sha(Path(__file__)),
               meta=dict(lb=lb_info, reg=reg_info), seed=SEED, draws=DRAWS)
    for key, members in sets.items():
        out[key] = subset(members, names)
    if all("full" in r["scores"] for r in lb):
        out["lb"]["full_bf16"] = math.fsum(r["scores"]["full"]["lb"] for r in lb)
    for key, group in (("by_task", lambda r: r["task"]),
                       ("by_length", lambda r: ("4-8k" if r["cut"] < 8192 else
                                                 "8-12k" if r["cut"] < 12288 else "12-16k"))):
        groups = defaultdict(list)
        for r in rows:
            groups[group(r)].append(r)
        out[key] = {k: subset(members, names) for k, members in sorted(groups.items())}
    path = ROOT / task["tag"]
    save(path / "summary.json", out)
    (path / "report.md").write_text(render(out), encoding="utf-8")
    print("pooled", task["tag"], {n: (v["performance"], v["delta_pp"], v["ratio"])
                                 for n, v in out["all"]["candidates"].items()})
