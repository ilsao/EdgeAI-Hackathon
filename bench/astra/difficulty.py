"""Audit of 85 old QuALITY prefixes and paired losses. No decoding or fitting.

Resident stats task: {"op":"difficulty","source":"pooled1"}, one rank.
All feature definitions depend on prefixes and frozen spectra alone. Never
load decoded strings, answer keys, calibration data, or other experiments.
"""
from collections import Counter
from pathlib import Path

import numpy as np

from config import read, save, sha
from pooled import BF, V13, ROOT, check
import regress

A, B, C = "asp_d250", "asp_d300", "asp_d395"
NAMES = (V13, A, B, C)
SEED, DRAWS = 13250395, 10000
POOLED_SHA = "d5a5bfe118508a9fb191eb6dab23703f253b758ce7fd7b94b3542e2644da0397"
GRID = np.array([1, 3, 8, 16, 24, 32])
FEATURES = {
    "n": "前綴長度",
    "band_mass": "邊際列的相對重要性總量",
    "band_energy": "邊際列的相對平方總量",
    "abs_mass": "邊際列的平均絕對重要性",
    "tail": "高優先 16 列外的重要性占比",
    "broad": "重播優先度分散程度",
    "peak_broad": "通用探針分散程度",
    "mismatch": "通用探針與重播的差異",
    "peak_cv": "通用探針跨位置變異係數",
    "cap": "大寫詞元比例",
    "rare": "唯一詞元占比",
    "distinct": "缺少重複左文的程度",
    "poly": "重現詞元中缺少相同前詞的比例",
}


def physics(x, s):
    # Same gram equivalence classes as gram_groups in d250. A repeated left
    # context is necessary for exact n-gram transfer, not sufficient for KV reuse.
    n = len(x)
    _, z = np.unique(x, return_inverse=True)
    singleton = []
    for width in (1, 2, 4, 8, 16):
        singleton.append(float((np.bincount(z) == 1).sum()) / n)
        if width < 16:
            key = np.pad(z[:-width] + 1, (width, 0)) * (n + 1) + z
            _, z = np.unique(key, return_inverse=True)
    # Integrate the sorted importance between the nominal residual budgets.
    # The 1.0-power coverage is based on s[14], not on the power-0.5 sum.
    lo, hi = [((b * n - 420000 - 138) // 15) / (n - 8) for b in (290, 510)]
    check(1 <= lo < hi and hi < 34 and len(s) == 25, n, lo, hi)
    edges = np.r_[lo, GRID[(GRID > lo) & (GRID < hi)], hi]
    v = np.interp(edges, GRID, s[6:12])
    def integrate(y):
        return float(np.diff(edges) @ ((y[1:] + y[:-1]) / 2))
    prior = (.075, .15, .28, .44, .55)
    f = dict(n=n, band_mass=integrate(v)/288,
             band_energy=integrate(v*v)/288 * (s[2]/s[3])**2,
             abs_mass=integrate(v)*s[2]/(hi-lo), tail=1-s[14], broad=s[16]**2,
             peak_broad=s[20]**2, mismatch=1-s[24], peak_cv=s[22], cap=s[1],
             rare=singleton[0], distinct=sum(a*b for a,b in zip(singleton, prior))/sum(prior),
             poly=(singleton[1]-singleton[0])/max(1e-12, 1-singleton[0]))
    check(f.keys() == FEATURES.keys() and np.isfinite(list(f.values())).all(), n)
    return f


def prefixes(folder):
    _, groups = regress.plan()
    docs = {k: groups[k] for k in sorted(groups) if groups[k][0]["task"] == "quality"}
    check(len(docs) == 85 and all(len(v) == 4 for v in docs.values()), "groups")
    f = ROOT / "spectra"
    task = read(f / "run.json")
    check(task["parts"] == 16 and task["op"] == "spectra", "spectra")
    features, inputs = {}, {}
    for i in range(16):
        path = f / f"{i}.json"
        inputs[i] = sha(path)
        for row in read(path):
            k = row["id"]
            if k not in docs or row["kind"] != "quality":
                continue
            ref = docs[k][0]
            check(k not in features and ref["cut"] == row["n"], k)
            x = np.array(regress.token_bytes(ref, True), dtype=np.int64)
            features[k] = physics(x, row["spectrum"])
    check(features.keys() == docs.keys(), "spectra coverage")
    save(folder / "features.json", dict(plan=regress.DIGEST, spectra=inputs,
         source=sha(Path(__file__)), features=features))
    return docs, np.array([[features[k][key] for key in FEATURES] for k in docs])


def paired(docs):
    path = ROOT / "pooled1/summary.json"
    check(sha(path) == POOLED_SHA, "pooled1")
    summary = read(path)
    refs = {r["id"]: r for g in docs.values() for r in g}
    results, hard, packets = {key: {} for key in refs}, {}, {}
    runs = {r["tag"]: r for r in summary["meta"]["reg"]}
    for tag, names in (("guard", [V13]), ("guard3", [A, B, C])):
        seen = set()
        run = runs[tag]
        check(run["plan"] == regress.DIGEST, tag)
        for record in run["shards"]:
            path = ROOT / tag / f"{record['part']}.json"
            check(sha(path) == record["sha256"], tag, path)
            for row in read(path)["rows"]:
                if row["task"] != "quality":
                    continue
                key = row["id"]
                check(key not in seen and all(row[t] == refs[key][t] for t in
                      ("doc", "prefix_sha256", "suffix_sha256", "cut", "length")), tag, key)
                seen.add(key)
                check(hard.setdefault(key, row["hard"]) == row["hard"], key)
                for name in [BF, *names]:
                    v = row["scores"][name]
                    check(results[key].setdefault(name, v) == v, key, name)
                    if name != BF:
                        cost = row["cost"][name]
                        sig = (cost["size"], cost["sha256"])
                        check(packets.setdefault((row["doc"], name), sig) == sig, key, name)
        check(seen == refs.keys(), tag)
    def get(field):
        return {k: np.array([v[k][field] for v in results.values()], int).reshape(-1,4)
                for k in (BF, *NAMES)}
    sizes = {k: np.array([packets[(d,k)][0] for d in docs]) for k in NAMES}
    hits = get("score")
    for name in NAMES:
        c = summary["quality"]["candidates"][name]
        check(c["score"] == hits[name].sum() and c["size"] == sizes[name].sum(), name)
    return hits, get("agreement"), get("invalid"), sizes, np.array([hard[k] for k in refs]).reshape(-1,4)


def transitions(a, b, y, invalid, hard):
    losses, wins = y[a]*(1-y[b]), y[b]*(1-y[a])
    total = lambda x: int(x.sum())
    def histogram(x):
        return {str(k):int(v) for k,v in sorted(Counter(x.sum(1)).items())}
    return dict(pair=[a,b], losses=total(losses), wins=total(wins),
                losses_bf=total(losses*y[BF]), wins_bf=total(wins*y[BF]),
                losses_hard=total(losses*hard), wins_hard=total(wins*hard),
                losses_invalid=total(losses*invalid[b]), wins_invalid=total(wins*invalid[a]),
                any_loss=total(losses.any(1)), loss_distribution=histogram(losses),
                net_distribution=histogram(losses-wins),
                both=total(losses.any(1) & wins.any(1)))


def clusters(opportunity, lost, strata, rng):
    # Under the null, distribute losses within the same exposure strata.
    opp = opportunity.ravel().astype(bool)
    obs = int((lost.sum(1)*(lost.sum(1)-1)//2).sum())
    simulation = np.zeros((DRAWS, opp.size), dtype=np.int8)
    for st in np.unique(strata):
        idx = np.flatnonzero(opp & (strata.ravel() == st))
        k = int(lost.ravel()[idx].sum())
        if k:
            chosen = np.argpartition(rng.random((DRAWS,len(idx))), k-1, axis=1)[:, :k]
            simulation[np.arange(DRAWS)[:,None], idx[chosen]] = 1
    n = simulation.reshape(DRAWS,-1,4).sum(2)
    null = (n*(n-1)//2).sum(1)
    return dict(observed=obs, expected=float(null.mean()),
                p=float((1+(null >= obs).sum())/(1+DRAWS)))


def ranks(x):
    _, i, n = np.unique(x, return_inverse=True, return_counts=True)
    return (n.cumsum() - .5 * n)[i]


def correlations(x, targets, strata, rng):
    # All 13 features are tested simultaneously. Recompute only the primary
    # contrast under permutations, retaining all ties and correlations in X.
    X = np.column_stack([ranks(v) for v in x.T])
    Y = np.column_stack([ranks(v) for v in targets.values()])
    permutations = np.empty((DRAWS, x.shape[0]), dtype=int)
    for st in np.unique(strata):
        rows = np.flatnonzero(strata == st)
        X[rows] -= X[rows].mean(0)
        Y[rows] -= Y[rows].mean(0)
        permutations[:, rows] = rows[rng.random((DRAWS,len(rows))).argsort(1)]
    def norm(z):
        return z / np.maximum(np.linalg.norm(z, axis=0, keepdims=True), 1.e-12)
    X, Y = norm(X), norm(Y)
    point = X.T @ Y
    null = np.abs(Y[permutations,0] @ X)
    results = {}
    for i, key in enumerate(FEATURES):
        threshold = abs(point[i,0]) - 1.e-12
        def p(v):
            return float((1 + (v >= threshold).sum()) / (DRAWS+1))
        results[key] = dict(zip(targets, point[i].tolist()),
                            p=p(null[:,i]), p_max=p(null.max(1)))
    return results


def spending(x, sizes, hits, rng):
    # Frozen fractional upgrades by priority per extra byte at equal expected
    # corpus cost. The single boundary probability interpolates WHOLE packets.
    extra = sizes[A]-sizes[C]
    budget = int((sizes[B]-sizes[C]).sum())
    check(np.all(extra > 0) and 0 < budget < extra.sum(), "packet sizes")
    uniform = float(budget / extra.sum())
    weights = {"uniform": np.full(len(extra), uniform)}
    for key in ("band_mass", "band_energy", "mismatch", "distinct"):
        priority = x[:,list(FEATURES).index(key)] / extra
        order = np.argsort(-priority, kind="stable")
        w = np.empty_like(priority)
        costs = extra[order]
        w[order] = np.clip((budget-costs.cumsum()+costs)/costs, 0., 1.)
        check(abs(w @ extra-budget) < .01, key)
        weights[key] = w
    lift = (hits[A]-hits[C]).sum(1)
    sample = rng.integers(len(extra), size=(DRAWS,len(extra)))
    base = int(hits[C].sum())
    out = {}
    for key, w in weights.items():
        # Re-center each resample at its own expected byte cost. Keep
        # probabilities fixed to avoid optimizing or refitting priorities.
        du = (w * extra)[sample].sum(1) / extra[sample].sum(1)
        delta = (w*lift)[sample].sum(1) - du*lift[sample].sum(1)
        out[key] = dict(expected_correct=float(base + w @ lift),
                        expected_upgrades=float(w.sum()),
                        advantage=float((w-uniform) @ lift),
                        bootstrap_ci=np.quantile(delta,[.025,.975]).tolist())
    return out


def render(r):
    lines = [
        "# 延後提問的 QuALITY 壓縮誤差",
        "",
        "固定舊回歸 85 篇，每篇四題。四題共用同一份壓縮封包，總 bytes 每篇只算一次。"
        "資料來自 pooled1 的 guard、guard3。所有分析只用這 340 題。"
        "這是多次檢視後的機制診斷，無法估計官方通過率。",
        "",
        "|版本|答對|保住 BF16 正確|與 BF16 文本相同|格式無效|困難題答對|總 bytes|",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for k, v in r["scores"].items():
        lines.append(f"|{k}|{v['correct']}|{v['retained']}|{v['same']}|{v['invalid']}|{v['hard']}|{v['size']}|")
    lines.extend([
        "",
        f"困難題共 {r['hard']} 題。失題表示左側版本答對且右側答錯，得題反之。"
        "格式欄僅統計答錯的一側選項無效的變化。",
        "",
        "|版本變化|失題／得題|BF16 正確時|困難題|格式無效|有失題篇數|同篇有得有失|",
        "|---|---:|---:|---:|---:|---:|---:|",
    ])
    for v in r["transitions"]:
        pair = " → ".join(v["pair"])
        values = [f"{v['losses'+s]}／{v['wins'+s]}" for s in ("", "_bf", "_hard", "_invalid")]
        lines.append(f"|{pair}|" + "|".join(values) + f"|{v['any_loss']}|{v['both']}|")
    primary = r["transitions"][-1]
    lines += ["", "## 同篇失題是否集中", ""]
    for title, key in (("失題", "loss_distribution"), ("淨失題", "net_distribution")):
        lines.append("d250 → d395 每篇" + title + "分布為 " +
                     "、".join(f"{k} 題有 {v} 篇" for k,v in primary[key].items()) + "。")
    lines += [
        "",
        "依序記錄 v13、d250、d300、d395 的正確性，1 為答對。各路徑題數如下。",
        "",
        "、".join(f"`{k}` {v}" for k,v in r["trajectories"].items()) + "。",
        "",
        f"d250 與 d395 同對錯、d300 相反共 {r['reversals']} 題。"
        "三版同時更動 PQ 列數與還原校正增益（0.8、1.45、1.65），不能單獨歸因於降位元率。",
        "",
        "集中度統計同一篇內的失題配對數，每篇失 k 題貢獻 k(k−1)/2。"
        "以左側答對的題為母體，在 BF16 正確性、難度及文章長度五分組內隨機重排失題 10,000 次，單側檢驗失題是否集中。"
        "d250 → d395 是主要比較，其他比較僅作參考。",
        "",
        "|版本變化|實際配對|虛無期望|單側 p|",
        "|---|---:|---:|---:|",
    ]
    for k, v in r["clusters"].items():
        lines.append(f"|{k}|{v['observed']}|{v['expected']:.2f}|{v['p']:.3f}|")
    lines += [
        "",
        "## 提問前特徵與文章風險",
        "",
        "主要結果為每篇 d250 − d395 的淨答對題數，正值表示提高壓縮率後變差。"
        "另列 BF16 答對時的淨失題數及與 BF16 回答完全相同的淨減少數。"
        "各欄為 85 篇 Spearman 相關。控制長度時將文章依長度分成五等份，"
        "在各組內分別減去特徵及結果的平均秩，並在組內重排。"
        "p 值只檢驗主要結果，10,000 次雙側重排以 13 特徵的最大絕對相關校正。"
        "兩套分析另需考慮重複檢驗。",
        "",
        "|特徵|淨失題|校正 p|控長度|校正 p|控長度 BF16 保留損失|控長度文本一致損失|",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for key, label in FEATURES.items():
        v, w = r["raw"][key], r["blocked"][key]
        lines.append(f"|{label}|{v['net']:+.3f}|{v['p_max']:.3f}|{w['net']:+.3f}|{w['p_max']:.3f}|"
                     f"{w['retention']:+.3f}|{w['same']:+.3f}|")
    lines += [
        "",
        "重要性取自 asp_bridge 的重播訊號，依頭敏感度正規化、數字與大寫乘二。"
        "將優先度除以整體均值，按排名由高到低，每詞元 1、3、8、16、24、32 列取樣。"
        "邊際區間為兩預算 b∈{290,510} 的每詞元列數 ⌊(bn−420138)/15⌋/(n−8) 之間。"
        "以線性內插及梯形積分估計占全體 288 列的比重，超過 32 的部分沿用最後取樣值。"
        "未包含潛變量殘差範數及重複詞組再分配，無法直接視作實際 PQ 誤差。",
        "",
        "分散程度為各頭相對均值正規化後取平方根，整體平均再平方。"
        "探針差異為 1 減去兩訊號的對數相關。左文重複度依 1、2、4、8、16 詞元唯一出現率，"
        "沿用 share_budget 的 0.075、0.15、0.28、0.44、0.55 加權。"
        "只用舊前綴，輸出特徵後才合併既有評分，未依結果訓練或搜尋門檻。",
        "",
        "## 固定整體 bytes 的診斷",
        "",
        "以 d395 為起點，升至 d250 的花費按各篇實際 bytes 差計，"
        "整體期望 bytes 固定為 d300 的成本。均勻策略讓每篇同機率升級。"
        "其他策略依特徵除以額外 bytes 由高到低升級，邊界文章用機率補齊預算。"
        "這項模擬需預知整批文件與兩版大小，僅用於檢查文章間挪用預算的潛力。"
        "區間為固定升級機率下重抽 85 篇，與各次等期望 bytes 的均勻策略比較，未校正多重比較。",
        "",
        "|升級優先度|期望升級篇數|期望答對|相對均勻多答對|95% 文章自助區間|",
        "|---|---:|---:|---:|---:|",
    ]
    for k, v in r["spending"].items():
        lo, hi = v["bootstrap_ci"]
        lines.append(f"|{FEATURES.get(k, '均勻')}|{v['expected_upgrades']:.2f}|{v['expected_correct']:.2f}|"
                     f"{v['advantage']:+.2f}|[{lo:+.2f}, {hi:+.2f}]|")
    return "\n".join(lines)+"\n"


def run(task, model, tok):
    check(task.get("source", "pooled1") == "pooled1" and task["parts"] == 1, "scope")
    folder = ROOT / task["tag"]
    docs, x = prefixes(folder)
    y, same, invalid, sizes, hard = paired(docs)
    rng = np.random.default_rng(SEED)
    bands = x[:,0].argsort(kind="stable").argsort() // 17
    strata = 4*bands[:,None] + 2*hard + y[BF]
    pairs = ((V13,A), (V13,B), (V13,C), (A,B), (B,C), (A,C))
    scores = {k: dict(correct=int(v.sum()), retained=int((v*y[BF]).sum()),
                      same=int(same[k].sum()), invalid=int(invalid[k].sum()),
                      hard=int((v*hard).sum()), size=int(sizes[k].sum()) if k in sizes else "—")
              for k,v in y.items()}
    trajectories = Counter("".join(map(str, bits)) for bits in zip(*(y[k].ravel() for k in NAMES)))
    targets = dict(net=(y[A]-y[C]).sum(1), retention=((y[A]-y[C])*y[BF]).sum(1),
                   same=(same[A]-same[C]).sum(1), lost=(y[A]*(1-y[C])).sum(1),
                   vs_v13=(y[V13]-y[C]).sum(1))
    out = dict(pooled1=POOLED_SHA, features=sha(folder/"features.json"), seed=SEED, draws=DRAWS,
               scores=scores, hard=int(hard.sum()), trajectories=dict(sorted(trajectories.items())),
               reversals=int(((y[A]==y[C]) & (y[A]!=y[B])).sum()),
               transitions=[transitions(a,b,y,invalid,hard) for a,b in pairs],
               clusters={f"{a} → {b}":clusters(y[a],y[a]*(1-y[b]),strata,rng) for a,b in pairs},
               raw=correlations(x,targets,np.zeros_like(bands),rng),
               blocked=correlations(x,targets,bands,rng), spending=spending(x,sizes,y,rng))
    save(folder/"summary.json", out)
    (folder/"report.md").write_text(render(out), encoding="utf-8")
    print(task["tag"], out["transitions"][-1], out["clusters"][f"{A} → {C}"])
