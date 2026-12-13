"""Validation-only allocation study on the historic RACE-high packs.

One invocation from the resident stats worker, after choices.run finished all
240 packs. Use op="rate_choice", source="ratechoice", parts=1. Each pack has
one shared context and five continuations. All decision rules below are fixed,
with no fitting on dev. No rate map, thresholds or policy weights are exported.
"""
from decimal import Decimal
from pathlib import Path

import numpy as np
import torch

from choices import CACHE, DATA, LOCK, plan
from config import FILES, read, save, sha
from dispatch import POOL
from screen import get_objects, set_options


RATES = dict(r250=250, r300=300, r395=395, r500=500, r550=550)
TARGETS = (250, 300, 387.69, 395, 450, 500, 550)
INF = np.iinfo(np.int64).max // 4


def oracle(cost, score):
    """dp[s] = fewest whole packet bytes needed for exactly s hits.

    Keeping one minimum for each score is lossless because the bytes and hits
    of later packs are additive. No byte discretization or monotonicity assumed.
    """
    n, m = cost.shape
    dp = np.full(int(score.max(1).sum()) + 1, INF, dtype=np.int64)
    dp[0] = 0
    history = np.full((n, dp.size), -1, dtype=np.int16)
    for i in range(n):
        nxt = np.full_like(dp, INF)
        for j in range(m):
            hits = int(score[i, j])
            alt = dp[:dp.size - hits] + cost[i, j]
            better = alt < nxt[hits:]
            history[i, hits:][better] = j
            np.minimum(nxt[hits:], alt, out=nxt[hits:])
        dp = nxt

    def recover(hits):
        out = np.empty(n, dtype=int)
        for i in reversed(range(n)):
            j = out[i] = history[i, hits]
            if j < 0:
                raise ValueError("Unreachable oracle score")
            hits -= score[i, j]
        assert hits == 0
        return out
    return dp, recover


def allocate(cost, gain, budget):
    """Unlabelled batch allocation. Solve the dual, then spend any slack.

    At a given price in utility per byte, each pack independently maximizes
    predicted utility minus price times its bytes. Total cost is monotone
    non-increasing in price even when individual utility curves are nonconcave.
    """
    idx = np.arange(len(cost))
    if cost.min(1).sum() > budget:
        raise ValueError("Infeasible batch budget")
    low, high = 0., 1.
    for _ in range(58):
        price = (low + high) / 2
        pick = (gain - price * cost).argmax(1)
        if cost[idx, pick].sum() > budget:
            low = price
        else:
            high = price
    pick = (gain - high * cost).argmax(1)
    while True:
        paid = cost[idx, pick]
        slack = budget - paid.sum()
        assert slack >= 0
        dc = cost - paid[:, None]
        dg = gain - gain[idx, pick, None]
        valid = (dc > 0) & (dc <= slack) & (dg > 0)
        if not valid.any():
            return pick
        slope = np.divide(dg, dc, out=np.zeros_like(gain, dtype=float), where=valid)
        i, j = np.unravel_index(slope.argmax(), slope.shape)
        pick[i] = j


def local(rows, gain, rates, target):
    """A single-context policy without calibration, batch statistics or state.

    A log utility U(K) = a log K has derivative a / K. Estimate its slope
    a from this context's two endpoints. Price rows at a / K_target and
    maximize the actual predicted curve minus that charge. Only curvature
    differences can move the selection away from the nominal target.
    """
    x = 1. / rates
    K = np.interp(1. / target, x, rows)
    a = (gain[-1] - gain[0]) / np.log(rows[-1] / rows[0])
    if a <= 0:
        return int(np.abs(x - 1. / target).argmin())
    return int(np.argmax(gain - (a / K) * rows))


def _features(mod, obj, ids, scores, peaks, budgets):
    """Purely prefix-based proxies. No question tokens, teacher logits or hits.

    Approximate the row permutation of asp_dynamic. The actual projection
    error is unavailable from the replay cache, so assume unit residual norm.
    Probe utility integrates an *independent* generic continuation's peak
    contributions over the resulting nested sets of refined rows.
    """
    n = ids.numel()
    if scores.shape != (36, 8, n) or peaks.shape != scores.shape:
        raise ValueError("Unexpected probe dimensions")
    cls = obj.tclass[ids.clamp_max(len(obj.tclass) - 1)].cuda()
    boost = torch.ones(n, device="cuda")
    boost[cls == 1] = obj.boost_num
    boost[cls == 2] = obj.boost_cap
    groups = mod.gram_groups(mod.lexical_rows(ids))
    rank = mod.share_budget(obj.select(scores, obj.head_power) * boost,
                            groups, obj.repeat_discount)
    detail = max(1, int(n * obj.plain / 148))
    rows = np.maximum(1, ((budgets * n - obj.overhead - 138 * detail) / obj.price).astype(int))
    if np.any(np.diff(rows) <= 0) or rows[-1] > 288 * (n - 8):
        raise ValueError("Unexpected row counts")
    order = rank.flatten().topk(int(rows[-1]), sorted=True).indices
    last = torch.as_tensor(rows - 1, device="cuda")

    def coverage(x):
        w = x.flatten().float().clamp_min(0)
        return w[order].cumsum(0)[last] / w.sum().clamp_min(1.e-20)

    # First-moment coverage models exposure, squared weights approximate
    # variance reduction for independent row errors. These are diagnostics,
    # not probabilities of a correct answer.
    probe = obj.select(peaks, obj.head_power).clamp_min(0)
    curves = torch.stack([coverage(rank), coverage(probe), coverage(probe.square())]).cpu().double().numpy()
    replay, future, square = curves
    if not np.isfinite(curves).all():
        raise ValueError("Invalid replay/probe coverage")
    unique = [int(g.max()) + 1 for g in groups[:3]]
    novelty = np.mean(np.asarray(unique) / n)
    # Fixed controls: equal value per unit log density, and weighting by
    # mean distinct 1/2/4-gram fraction. No learned mixture coefficients.
    log_k = np.log(rows / rows[0])
    return dict(rows=rows.tolist(), distinct=unique,
                curves=dict(length=log_k.tolist(), lexical=(novelty * log_k).tolist(),
                            replay=replay.tolist(), probe=future.tolist(), probe_sq=square.tolist()))


def _collect(task, model, tok):
    root = POOL / "results" / task.get("source", "ratechoice")
    spec = read(root / "run.json")
    rates = task.get("rates", RATES)
    labels = sorted(rates, key=rates.get, reverse=True)  # cheaper to more costly
    if len(labels) != 5 or len(set(rates.values())) != 5 or min(rates.values()) <= 0:
        raise ValueError("Need five positive and distinct nominal rates")
    packs = sorted(plan(spec), key=lambda r: r["dev"])
    if len(packs) != 240 or spec.get("fast") or not spec.get("cache_future"):
        raise ValueError("Use 240 packs, cached=True, cache_future=True, fast=False")
    if set(spec["variants"]) != {"asp_dynamic"}:
        raise ValueError("The row estimator currently supports asp_dynamic")
    opts = spec["variants"]["asp_dynamic"]
    base = {k: v for k, v in opts[labels[0]].items() if k != "residual_budget"}
    if any(dict(base, residual_budget=opts[k]["residual_budget"]) != opts[k] for k in labels):
        raise ValueError("Only residual_budget may differ across candidates")
    budgets = np.asarray([opts[k]["residual_budget"] for k in labels])
    mod, obj, source = get_objects(spec, model, tok)["asp_dynamic"]
    set_options(obj, base)
    if any((obj.density, obj.field_gain, obj.tilt, obj.broad_mix, obj.share,
            obj.priority_mix, obj.head_bias)):
        raise ValueError("The rank proxy assumes fixed, unmodified field priorities")
    features, paths = [], []
    for item in packs:
        ix, n = item["dev"], item["n"]
        path = root / f"race-{ix:03d}.json"
        # The opaque key only locates the probes. mmap avoids materializing
        # teacher logits. No dev*.pt file or suffix text is opened here.
        key = read(path)["fingerprint"]
        cache = torch.load(CACHE / f"{ix:03d}-{key}.pt", mmap=True,
                           map_location="cpu", weights_only=True)
        ids = torch.load(DATA / f"prefix{ix}.pt", map_location="cpu", weights_only=True)
        if cache["key"] != key or ids.shape != (n,):
            raise ValueError(f"Mismatched replay cache for pack {ix}")
        features.append(dict(dev=ix, n=n, **_features(
            mod, obj, ids, cache["scores"].cuda(), cache["peaks"].cuda(), budgets)))
        paths.append(path)
        del cache
    return spec, labels, np.asarray([rates[k] for k in labels]), source, features, paths


def _validation(paths, features, source, labels):
    """Only this evaluation pass reads correctness and BF16 metrics."""
    sizes, base, metrics = [], [], {k: [] for k in ("exact", "option_exact", "invalid",
                                                    "agree", "kl", "margin")}
    for path, f in zip(paths, features, strict=True):
        row = read(path)
        if (row["dev"], row["length"], row["fast"]) != (f["dev"], f["n"], False):
            raise ValueError(f"Stale pack {path}")
        ref = row["bf16"]
        candidates = [row["results"][k] for k in labels]
        if len(ref) != 5 or any(
                r["source"] != source or r["name"] != "asp_dynamic"
                or r["raw"] != f["n"] * 147456 or r["size"] <= 0
                or [q["gold"] for q in r["questions"]] != [q["gold"] for q in ref]
                for r in candidates):
            raise ValueError(f"Unpaired or inconsistent candidate at {path}")
        sizes.append([r["size"] for r in candidates])
        base.append([q["exact"] for q in ref])
        for k, values in metrics.items():
            values.append([[q[k] for q in r["questions"]] for r in candidates])
    y = {k: np.asarray(v) for k, v in metrics.items()}
    if not all(np.isfinite(v).all() for v in y.values()):
        raise ValueError("Nonfinite observations")
    return np.asarray(sizes), np.asarray(base), y


def _rank(x):
    _, ix, nums = np.unique(x, return_inverse=True, return_counts=True)
    return (nums.cumsum() - nums / 2)[ix]


def _rho(x, y):
    a, b = _rank(x), _rank(y)
    if np.ptp(a) == 0 or np.ptp(b) == 0:
        return None
    return round(float(np.corrcoef(a, b)[0, 1]), 5)


def marginal(labels, curves, cost, y):
    """Does a larger *predicted* benefit imply a larger realised benefit?"""
    result = {}
    for lo, hi in [(i, i + 1) for i in range(len(labels) - 1)] + [(0, len(labels) - 1)]:
        dc = cost[:, hi] - cost[:, lo]
        if (dc <= 0).any():
            raise ValueError("Higher budget failed to increase measured size")
        hits = (y["exact"][:, hi] - y["exact"][:, lo]).sum(1)
        dkl = (y["kl"][:, lo] - y["kl"][:, hi]).mean(1)
        dm = (y["margin"][:, hi] - y["margin"][:, lo]).mean(1)
        stats = {}
        for name, values in curves.items():
            gain = values[:, hi] - values[:, lo]
            density = gain / dc
            idx = np.argsort(density, kind="stable")
            stats[name] = dict(
                rho_hits=_rho(gain, hits), rho_kl=_rho(gain, dkl), rho_margin=_rho(gain, dm),
                rho_hits_per_byte=_rho(density, hits / dc),
                quartile_hits=[int(hits[s].sum()) for s in np.array_split(idx, 4)],
            )
        result[f"{labels[lo]}_to_{labels[hi]}"] = dict(
            extra_bytes=int(dc.sum()), delta_hits=int(hits.sum()),
            improved=int((hits > 0).sum()), worsened=int((hits < 0).sum()),
            unchanged=int((hits == 0).sum()), predictors=stats,
        )
    return result


def _analyze(labels, rates, targets, features, cost, bf, y):
    n, m = cost.shape
    raw = sum(f["n"] for f in features) * 147456
    total = int(bf.sum())
    if total == 0:
        raise ValueError("Zero BF16 denominator")
    idx = np.arange(n)
    hit = y["exact"].sum(2)
    dp, recover = oracle(cost, hit)
    curves = {name: np.asarray([f["curves"][name] for f in features])
              for name in features[0]["curves"]}
    # Paired cluster bootstrap. A pack, including all five questions, is the
    # resampling unit. Policies are kept fixed, with no re-optimization.
    boot = np.random.default_rng(41845).integers(0, n, (2000, n))
    denom = bf.sum(1)[boot].sum(1)
    levels = cost.sum(0)

    def interval(delta):
        draws = delta[boot].sum(1)
        return np.percentile(100 * draws / denom, [2.5, 97.5]).tolist()

    def score(pick, ref=None):
        chosen = y["exact"][idx, pick]
        corr = int(chosen.sum())
        size = int(cost[idx, pick].sum())
        retained = int((chosen * bf).sum())
        report = dict(bytes=size, ratio=raw / size, hits=corr, performance=100 * corr / total,
                      retention=100 * retained / total, lost=total - retained, rescued=corr - retained,
                      option_hits=int(y["option_exact"][idx, pick].sum()),
                      invalid=int(y["invalid"][idx, pick].sum()),
                      agreement=float(y["agree"][idx, pick].mean()),
                      kl=float(y["kl"][idx, pick].mean()),
                      counts={label: int((pick == j).sum()) for j, label in enumerate(labels)})
        if ref is not None:
            d = chosen - y["exact"][:, ref]
            report.update(delta_hits=int(d.sum()), gains=int((d > 0).sum()), losses=int((d < 0).sum()),
                          delta_pp_ci95=interval(d.sum(1)))
        # Uniform controls can jump a whole level if e.g. r395 measures 394x.
        # Match the actual spend via the expected score of a random allocation
        # between the two adjacent levels. Hold the mixing weight fixed in CI.
        hi = max(1, min(m - 1, int(np.searchsorted(levels, size))))
        lo = hi - 1
        w = float((size - levels[lo]) / (levels[hi] - levels[lo]))
        d = chosen.sum(1) - ((1. - w) * hit[:, lo] + w * hit[:, hi])
        report["matched_cost"] = dict(low=labels[lo], high=labels[hi], share_high=w,
                                      delta_hits=float(d.sum()), delta_pp_ci95=interval(d))
        return report

    uniform = {k: score(np.full(n, j)) for j, k in enumerate(labels)}
    required = (95 * total + 99) // 100
    attainable = np.flatnonzero((dp < INF) & (np.arange(len(dp)) >= required))
    best95 = score(recover(int(attainable[np.argmin(dp[attainable])]))) if len(attainable) else None
    frontier = {}
    smallest = INF
    for s in reversed(range(len(dp))):
        if dp[s] < smallest:
            smallest = int(dp[s])
            frontier[str(s)] = smallest
    stats = dict(packs=n, questions=int(bf.size), bf16=total, raw=raw, labels=labels,
                 uniform=uniform, oracle_at_95=best95, required_hits=required,
                 frontier_min_bytes=frontier, marginal=marginal(labels, curves, cost, y),
                 targets={})
    for target in targets:
        B = int(Decimal(raw) / Decimal(str(target)))
        local_picks = {name: np.array([local(np.asarray(f["rows"]), g, rates, target)
                                       for f, g in zip(features, gains, strict=True)])
                       for name, gains in curves.items()}
        feasible = np.flatnonzero(dp <= B)
        fixed = np.flatnonzero(cost.sum(0) <= B)
        # Predeclared control is the highest-budget feasible uniform setting.
        # The estimate does not use which setting actually scored best.
        ref = int(fixed[-1]) if len(fixed) else None
        item = dict(budget=B, control=labels[ref] if ref is not None else None,
                    local={name: score(pick, ref) for name, pick in local_picks.items()},
                    oracle=None, batch={})
        if len(feasible):
            item["oracle"] = score(recover(int(feasible[-1])), ref)
            assert item["oracle"]["bytes"] == dp[feasible[-1]]
            assert item["oracle"]["hits"] == feasible[-1]
            item["batch"] = {name: score(allocate(cost, gains, B), ref)
                             for name, gains in curves.items()}
            # Compare with a label-independent random mixture of the adjacent
            # fixed levels at the same expected cost. Not a hard-budget policy.
            if ref is not None:
                nxt = min(m - 1, ref + 1)
                w = (0. if nxt == ref else
                     (B - cost[:, ref].sum()) / (cost[:, nxt].sum() - cost[:, ref].sum()))
                item["adjacent_expected_hits"] = float(
                    hit[:, ref].sum() * (1 - w) + hit[:, nxt].sum() * w)
        for method in ("local", "batch"):
            for entry in item[method].values():
                entry["feasible"] = entry["bytes"] <= B
                if entry["feasible"]:
                    assert entry["hits"] <= item["oracle"]["hits"]
                    if "adjacent_expected_hits" in item:
                        entry["vs_expected_hits"] = entry["hits"] - item["adjacent_expected_hits"]
        stats["targets"][str(target)] = item
    return stats


def _markdown(out):
    lines = [
        "# RACE 前綴倍率分配",
        "",
        f"沿用 {out['packs']} 組歷史開發前綴，每組五題，共 {out['questions']} 題。"
        f"BF16 首 token 答對 {out['bf16']} 題，95% 門檻為 {out['required_hits']} 題。"
        "答案以完整詞彙表 greedy argmax 的單一 A–D token 判定。"
        "每組前綴只計一次封包大小。這項篩選無法估計完整生成或官方成績。",
        "",
        "| 固定檔位 | 實測倍率 | 答對 | 相對 BF16 | BF16 答對保留率 | KL |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for label, row in out["uniform"].items():
        lines.append(f"| {label} | {row['ratio']:.2f}× | {row['hits']} | "
                     f"{row['performance']:.2f}% | {row['retention']:.2f}% | {row['kl']:.4f} |")
    best = out["oracle_at_95"]
    lines.extend([
        "",
        "## 理想上界與前綴估計",
        "",
        "理想上界可事先看到每組五題的成績。動態規劃對每個累計答對數保留最少位元組，"
        "精確求出五檔候選在總預算內的最高分。此上界不能直接部署。",
        "",
        (f"准許預知成績時，達 95% 的最高倍率為 {best['ratio']:.2f}×。"
         if best else "即使預知成績，五檔可選集合仍達不到 95%。"),
        "",
        "主要前綴估計 probe 以重播重要性近似高精度列排序，使用另一組通用探測指令的"
        "注意力峰值估算各檔累計保護的貢獻。缺少真實投影誤差時假設殘差尺度一致。"
        "額外對照包含只看長度、詞組多樣性、重播覆蓋率與探測峰值平方。",
        "",
        "批次法以所有前綴實測封包大小和預估效益搜尋每位元組價格。"
        "逐包法只從該前綴的兩個端點估計對數效益斜率，按名義目標檔推算價格，"
        "無法保證總倍率。✗ 標出實測低於門檻的逐包結果。"
        "隨機混合欄以相鄰固定檔按預算線性插值，僅在期望值上滿足預算。",
        "",
        "| 目標 | 固定對照 | 隨機混合期望答對 | 上界答對 | 批次 probe 答對／倍率 | 逐包 probe 答對／倍率 |",
        "|---|---|---:|---:|---:|---:|",
    ])

    def fmt(row):
        if not row:
            return "無可行解"
        return f"{row['hits']}／{row['ratio']:.2f}×" + ("" if row["feasible"] else " ✗")

    for target, val in out["targets"].items():
        exp = val.get("adjacent_expected_hits")
        exp = f"{exp:.1f}" if exp is not None else "—"
        oracle_hits = val["oracle"]["hits"] if val["oracle"] else "—"
        lines.append(f"| {target}× | {val['control'] or '—'} | {exp} | {oracle_hits} | "
                     f"{fmt(val['batch'].get('probe'))} | {fmt(val['local']['probe'])} |")
    lines.extend([
        "",
        "以下以 probe 各自的實測大小配對隨機混合對照，以免檔位間隔誇大改善。"
        "括號為相對 BF16 差值的 95% 百分位區間，單位為百分點。",
        "",
        "| 目標 | 批次答對差（區間） | 逐包答對差（區間） |",
        "|---|---:|---:|",
    ])
    def matched(row):
        if not row:
            return "無可行解"
        m = row["matched_cost"]
        lo, hi = m["delta_pp_ci95"]
        return f"{m['delta_hits']:+.1f}（{lo:+.2f}, {hi:+.2f}）" + ("" if row["feasible"] else " ✗")

    for target, val in out["targets"].items():
        lines.append(f"| {target}× | {matched(val['batch'].get('probe'))} | "
                     f"{matched(val['local']['probe'])} |")
    lines.extend([
        "",
        "## 增加高精度列的邊際效益",
        "",
        "下表使用 Spearman 相關。KL 改善為低預算 KL 減高預算 KL。"
        "依預估效益除以新增位元組排序後，四分組由低到高，各有 60 組前綴。",
        "",
        "| 增加預算 | 進步／退步組數 | 答對差 | probe 與答對差 | probe 與 KL 改善 | 四分組答對差 |",
        "|---|---:|---:|---:|---:|---|",
    ])
    for key, val in out["marginal"].items():
        p = val["predictors"]["probe"]
        lines.append(f"| {key} | {val['improved']}／{val['worsened']} | {val['delta_hits']} | "
                     f"{p['rho_hits']} | {p['rho_kl']} | {p['quartile_hits']} |")
    lines += [
        "",
        "summary.json 提供各法與最高可行固定預算的配對差、以整組前綴重抽 2,000 次的"
        "95% 百分位區間（百分點），以及各檔位使用數。區間條件為已選定的分配，"
        "未校正重複比較。開發集僅用於檢驗固定規則，不擬合參數或匯出有標籤的分配表。"
        "若要學習分配器，須另取不重疊的訓練語料，並保留未用過的驗證資料。",
    ]
    return "\n".join(lines) + "\n"


@torch.inference_mode()
def run(task, model, tok):
    if task.get("parts", 1) != 1:
        raise ValueError("Use one stats worker for rate_choice")
    spec, labels, rates, source, features, paths = _collect(task, model, tok)
    root = POOL / "results" / task["tag"]
    # Keep label-free predictions auditable and separate from the score report.
    save(root / "proxies.json", dict(labels=labels, packs=features))
    cost, bf, y = _validation(paths, features, source, labels)
    targets = task.get("targets", TARGETS)
    if not targets or min(targets) <= 0:
        raise ValueError("Expected positive target ratios")
    out = _analyze(labels, rates, targets, features, cost, bf, y)
    out.update(source=spec["tag"], manifest=LOCK, codec_sha=source,
               assets_sha=sha(FILES / "asp_dynamic/assets.pt"), analysis_sha=sha(Path(__file__)),
               nominal_rates=dict(zip(labels, rates.tolist())), options=spec["variants"]["asp_dynamic"])
    save(root / "summary.json", out)
    report = _markdown(out)
    (root / "report.md").write_text(report, encoding="utf-8")
    print(report)
