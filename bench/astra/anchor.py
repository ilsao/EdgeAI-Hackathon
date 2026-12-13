"""Capacity-only sensitivity to the historical v13 ratio, after release lock.

Every calculation uses measured, matched torch.save bytes. No answers or
quality scores enter the analysis. Do not use these data for selection.
"""
from pathlib import Path
import numpy as np

from config import read, save, sha
from dispatch import POOL
from panels import sampled, SEED, COUNT, SIZE

ROOT = POOL/"results"
BASE = "v13_r180"
CODECS = [BASE, "asp_zephyr", "asp_keel"]
MINIMUM = 180355   # lower inclusive edge if 180.36 was rounded to nearest .01
TARGET = 387680
LOCK = Path(__file__).with_name("blind-lock.json")


def load(tags, count, mode, expect, digests):
    locks = read(LOCK)
    joined = {}
    for tag in tags:
        d = ROOT/tag
        spec = read(d/"run.json")
        assert spec["parts"]==16 and spec["kind"]=="formal"
        assert bool(spec.get("prompt"))==bool(mode)
        seen = set()
        digests[tag] = []
        for i in range(16):
            path = d/f"{i}.json"
            part = read(path)
            digests[tag].append(sha(path))
            assert part["part"]==i and part["split"]==spec["split"]
            for row in part["rows"]:
                key = row["id"]
                assert key not in seen
                seen.add(key)
                raw = 147456 * (row["n"] if mode else row["cut"])
                item = joined.setdefault(key, dict(raw=raw))
                assert item["raw"]==raw
                for name in CODECS:
                    if name not in row["cost"]:
                        continue
                    assert part["files"][name]==locks[name] and name not in item
                    cost = row["cost"][name]
                    assert cost["raw"]==raw and 0<cost["size"]<=2*raw
                    item[name]=cost["size"]
        assert len(seen)==len(joined)==count
    ids = sorted(joined)
    a = np.array([[joined[k][t] for t in ["raw",*CODECS]] for k in ids],dtype=np.int64)
    for j,name in enumerate(CODECS,1):
        assert a[:,0].sum()==expect[name]["raw"] and a[:,j].sum()==expect[name]["size"]
    return ids, a


def upper(a, idx, rate):
    # Ratio constraints become two additive slacks. To rule out simultaneous
    # feasibility it suffices to find any nonnegative multiplier with negative
    # support, even allowing both protocols to be chosen adversarially per ID.
    x = 1000*a[:,:,0] - MINIMUM*a[:,:,1]
    y = 1000*a[:,:,0] - rate*a[:,:,idx]
    lo, hi = 0., 1.e6
    best = (float("inf"),0.)
    for _ in range(55):
        lam = 0. if _==0 else (lo+hi)/2
        z = y+lam*x
        modes = z.argmax(1)
        take = np.argpartition(z.max(1),-SIZE)[-SIZE:]
        chosen = (take,modes[take])
        value = z[chosen].sum()
        best = min(best,(value,lam))
        if x[chosen].sum()<0:
            lo=lam
        else:
            hi=lam
            if not lam:
                break
    # Independently evaluate the witness with arbitrary-precision integers.
    q = 10**7
    p = round(best[1]*q)
    assert p>=0
    score = sorted((max(p*int(i)+q*int(j) for i,j in zip(u,v)) for u,v in zip(x,y)),reverse=True)
    support = sum(score[:SIZE])
    return dict(rate_milli=rate, numerator=p, denominator=q, support=support,
                impossible=support<0)


def bound(a, idx):
    low, high = 0, 2000000
    while not upper(a,idx,high)["impossible"] and high<16000000:
        high*=2
    if not upper(a,idx,high)["impossible"]:
        return None
    while high-low>1:
        mid=(high+low)//2
        if upper(a,idx,mid)["impossible"]:
            high=mid
        else:
            low=mid
    return upper(a,idx,high)


def cohort(tags, full, n, delayed_ref, digests):
    dkeys, d = load(tags,n,0,delayed_ref,digests)
    fkeys, f = load([full],n,1,read(ROOT/full/"summary.json")["all"],digests)
    assert fkeys==dkeys
    a = np.stack([d,f],axis=1)
    draws = sampled(np.random.default_rng(SEED),n)
    # Randomize the order as argpartition returns unordered selections.
    order = np.random.default_rng(SEED+1).random(draws.shape).argsort(1)
    draws = np.take_along_axis(draws,order,axis=1)
    table=[]
    for k in range(0,SIZE+1,3):
        sums = f[draws[:,:k]].sum(1)+d[draws[:,k:]].sum(1)
        r = sums[:,0,None]/sums[:,1:]
        near = (1000*sums[:,0]>=MINIMUM*sums[:,1]) & (1000*sums[:,0]<(MINIMUM+10)*sums[:,1])
        table.append(dict(complete=k,close=int(near.sum()),
                    bands={name:np.quantile(r[:,j],[.05,.5,.95]).tolist() for j,name in enumerate(CODECS)},
                    simultaneous={name:int((near&(1000*sums[:,0]>=387685*sums[:,j+1])).sum())
                                  for j,name in enumerate(CODECS) if j}))
    cert={}
    for i,name in enumerate(CODECS[1:],2):
        cert[name] = dict(target=upper(a,i,TARGET),bound=bound(a,i))
    return dict(n=n,table=table,certificates=cert,
                sizes=a.tolist(),fields=["raw",*CODECS],order=["delayed","complete"])


def document(data):
    lines = ["# 用 v13 的官方倍率檢查本地假設","",
        "[作者紀錄](../../../oj_proxy/dxnn1u.md)為 180.36×。假設它是四捨五入到小數第二位的整體倍率，"
        "區間為 [180.355, 180.365)。只看相同版本的封包大小，未使用分數調參。作者與我們的題目、"
        "提示、硬體和程式環境都可能不同。這項事後檢查無法識別正式評測的提問時機。","",
        "每套題庫各抽 20,000 組，每組不重複抽 30 題，隨機指定其中 k 題採用完整提問。"
        "每版共用相同的題號與流程，使用相應原始與序列化 bytes 總和。v13 區間為第 5 至第 95 百分位。"
        "後兩欄計入同組 v13 落入上列區間且該版倍率取兩位後超過 387.68× 的次數，沒有檢查 Performance。","",
        "## 任選 30 題時的上界","",
        "每題有延後與完整兩種量測。令 R、V、C 分別是原始、v13、新版的 bytes。"
        "給定候選倍率 t，定義 X = R − 180.355 V 與 Y = R − t C。"
        "若兩個倍率同時成立，則對所有 λ ≥ 0，所選 30 題的 Σ(Y + λX) 必須非負。"
        "每個題號可任選較有利的流程，再取全體最高的 30 個值。若這個總和仍為負，該倍率在這份題庫上必然不可行。"
        "這只用到 v13 的下界，故結論對較窄區間也成立。","",
        "搜尋用浮點選擇 λ，最後將 λ 寫成分數，用 Python 整數重新計算總和正負。"
        "找到的上界未必最緊，沒有排除某個倍率也不代表可達。每一題只計一次，兩個版本必須用相同流程。"
        "[數值與證明用整數](summary.json)含每題兩套 bytes，無標籤、題號或回答。",""]
    for title,item in data["groups"].items():
        lines.extend(["## "+title,""])
        for name,result in item["certificates"].items():
            b=result["bound"]
            if b is not None:
                status="已排除" if result["target"]["impossible"] else "未排除"
                lines.append(f'* 在這套題庫及假設下，`{name}` 的倍率嚴格低於 {b["rate_milli"]/1000:.3f}×，'
                             f'對 387.68× 的判定為{status}。')
        lines.extend(["","| 完整題數 | v13 中位數 [區間] | v13 接近觀測 | Zephyr 中位數 | Keel 中位數 | 同時符合 Zephyr | 同時符合 Keel |",
                      "|---:|---:|---:|---:|---:|---:|---:|"])
        for row in item["table"]:
            bands=row["bands"]
            l,m,h=bands[BASE]
            z,k=CODECS[1:]
            both=row["simultaneous"]
            lines.append(f'| {row["complete"]} | {m:.2f} [{l:.2f}, {h:.2f}] | {row["close"]} | '
                         f'{bands[z][1]:.2f} | {bands[k][1]:.2f} | {both[z]} | {both[k]} |')
        lines.append("")
    return "\n".join(lines)+"\n"


def run(task,model,tok):
    refs={}
    primary=read(ROOT/"accept/summary.json")["lb"]["candidates"]
    short=read(ROOT/"repaudit/summary.json")["all"]
    tags = read(ROOT/"accept/run.json")["lb"]
    parts = [tag for tag in tags if set(read(ROOT/tag/"run.json")["names"]) & set(CODECS)]
    groups={"英文 LongBench 156 題":cohort(parts,"certfull",156,primary,refs),
            "短答複驗 600 題":cohort(["auditrep"],"repfull",600,short,refs)}
    folder=ROOT/task["tag"]
    data=dict(groups=groups,digests=refs,source=sha(Path(__file__)),seed=SEED,draws=COUNT,size=SIZE)
    save(folder/"summary.json",data)
    (folder/"report.md").write_text(document(data),encoding="utf-8")
