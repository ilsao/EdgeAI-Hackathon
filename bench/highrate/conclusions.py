"""Publish frozen-candidate results, ablations and integrity checks after validation."""
import ast,csv,hashlib,json,sys
import numpy as np
from report import OUT,DEST,ROOT,load

def main():
    job=sys.argv[1]
    dev=json.loads((DEST/'dev.json').read_text())
    hold=json.loads((DEST/'holdout.json').read_text())
    roles=json.loads((DEST/'frozen-candidates.json').read_text())['roles']
    hashes=json.loads((DEST/'submission-hashes.json').read_text())
    for role,name in roles.items():
        assert hashes[role]['arm']==name
        for f in ('assets.pt','compress.py'):
            assert hashes[role][f]==hashlib.sha256((ROOT/'highrate/candidates'/role/f).read_bytes()).hexdigest()
        package=ROOT/'highrate/candidates'/role
        assert (package/'assets.pt').stat().st_size<=100*2**20 and (package/'compress.py').stat().st_size<=2**20
        tree=ast.parse((package/'compress.py').read_text(encoding='utf-8'))
        for node in ast.walk(tree):
            if isinstance(node, (ast.Import,ast.ImportFrom)):
                modules=([n.name for n in node.names] if isinstance(node,ast.Import) else [node.module])
                assert all(m and (m.split('.')[0] in sys.stdlib_module_names or m.split('.')[0] in ('torch','transformers','numpy')) for m in modules)
                assert not getattr(node,'level',0)
    stress=json.loads((OUT/'stress.json').read_text())
    (DEST/'stress.json').write_text(json.dumps(stress,indent=2,ensure_ascii=False))
    rows=load(job)
    groups={}
    for i,r in enumerate(rows):groups.setdefault(r['task'],[]).append(i)
    rng=np.random.default_rng(185)
    draw=np.concatenate([rng.choice(v,(4000,len(v))) for v in groups.values()],1)
    ref=np.array([r['ref_score'] for r in rows]);base=np.array([r['razor_guarded']['score'] for r in rows])
    report=['# High-rate query-agnostic KV compression','',
            '候選依開發集凍結，留出集使用另一批 100 篇文章。壓縮率均為原始 bf16 總 bytes 除以 torch.save 總 bytes；Performance 以該批未壓縮總分為分母。','',
            '| 角色 | 配置 | 開發 壓縮率 / P | 留出 壓縮率 / P | 留出與 guarded 差（配對 95% 區間） | 留出檢索 | 留出平均 / P95 / 最大秒 | 16k 壓測秒 / 峰值 GiB |',
            '|---|---|---:|---:|---:|---:|---:|---:|']
    for role,name in roles.items():
        a,b=dev.get(name),hold[name]
        delta=np.array([r[name]['score'] for r in rows])-base
        lo,hi=np.percentile(100*delta[draw].sum(1)/ref[draw].sum(1),[2.5,97.5])
        training=f"{a['ratio']:.2f}× / {a['perf']:.2f}%" if a else '歷史對照'
        st=stress[name]
        report.append(f"| {role} | {name} | {training} | {b['ratio']:.2f}× / {b['perf']:.2f}% | {100*delta.sum()/ref.sum():+.2f} [{lo:+.2f}, {hi:+.2f}] | {b['retrieval']:.2f}/{b['retrieval_n']} | {b['mean']:.2f} / {b['p95']:.2f} / {b['worst']:.2f} | {st['total_s']:.2f} / {st['peak_allocated']/2**30:.2f} |")
    report+=['','## 獨立留出集的實測儲存與資源','',
             '| 配置 | 原始 bytes | torch.save bytes | 每原始元素 bits | 位置 | BF16 首尾 | K codes | V codes | K/V scale | 其他資料與封裝 | 超過 60 秒 | 留出峰值 GiB |',
             '|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|']
    raw=sum(r['raw'] for r in rows)
    for name in dict.fromkeys(roles.values()):
        d=hold[name]
        if 'parts' not in d:continue
        part=d['parts']
        assert sum(part)==d['wire']
        breakdown=[*part[:4],sum(part[4:6]),sum(part[6:])]
        columns=' | '.join(f'{size:,} ({100*size/d["wire"]:.1f}%)' for size in breakdown)
        report.append(f"| {name} | {raw:,} | {d['wire']:,} | {16/d['ratio']:.3f} | {columns} | {d['timeouts']} | {d['peak']:.2f} |")
    labels={r['id']:r['answers'] for r in json.loads((OUT/'holdout.json').read_text())}
    def match(answer,references):
        answer=' '.join(answer.casefold().split())
        refs=[' '.join(s.casefold().split()) for s in references if s.strip()]
        return int(answer in refs),int(any(ref in answer for ref in refs))
    ref_scores=[match(r['reference'],labels[r['id']]) for r in rows]
    exact,contained=map(sum,zip(*ref_scores))
    report+=['','## 字串評分敏感度','',
             '競賽附件說明忽略大小寫並給 0–1 分。LongBench-v1 的各任務內建評分器包含 F1、ROUGE、分類與檢索。下列兩項補充檢查分別使用忽略大小寫及統一空白後的整串相等、以及任一非空參考答案為預測的子字串。兩者僅供比較。','',
             '| 配置 | 完全相符題數／BF16 相符題數 | 含參考答案題數／BF16 含答案題數 |',
             '|---|---:|---:|']
    controls=list(dict.fromkeys(['razor_guarded',*roles.values(),'pq4_180']))
    for name in controls:
        a,b=map(sum,zip(*(match(r[name]['prediction'],labels[r['id']]) for r in rows)))
        report.append(f'| {name} | {a}/{exact} | {b}/{contained} |')
    with (DEST/'heldout-reference.csv').open('w') as f:
        writer=csv.writer(f);writer.writerow(['id','task','reference_score','bf16_prediction'])
        for row in rows:writer.writerow([row['id'],row['task'],row['ref_score'],row['reference']])
    report+=['','## 配對消融（相同開發集 100 題）','',
             '| 從 → 到 | 儲存 bytes 變化 | Performance 差（百分點） |','|---|---:|---:|']
    contrasts=[('tail15','q4_150'),('post15','q4_150'),('zipbf15','q4_150'),('q4_150','zip3_15'),
               ('zip3_15','plus3_15'),('q4_150','plus15'),('q4_100','dict4_10'),('zip3_10','dict3_10'),
               ('pq4_250','tc2_250'),('pq4_180','rd18'),('pq4_250','rd25'),('pq4_130','rd13'),
               ('pq4_165','pluspq_165'),('pq4_130','pluspq_130')]
    for old,new in contrasts:
        a,b=dev[old],dev[new]
        report.append(f"| {old} → {new} | {100*(b['wire']/a['wire']-1):+.2f}% | {b['perf']-a['perf']:+.2f} |")
    entropy=json.loads((DEST/'entropy-ablation.json').read_text())
    report+=['','## Field-wise 無損封裝消融','',
             '獨立的四篇文章使用相同選位、編碼與 metadata，僅替換儲存每個 field 的方式。以下使用完整 torch.save 容量。Zstd 使用既有本機函式庫，在研究環境驗證解包後每個 field 逐 byte 相等。提交版使用標準函式庫 zlib。','',
             '| 配置 | 原始 field | DEFLATE | Zstd | Zstd 相對 DEFLATE bytes |','|---|---:|---:|---:|---:|']
    for name in roles.values():
        articles=[r for r in entropy if r['arm']==name]
        assert len(articles)==4
        raw,plain,deflate,zstd=[sum(r[key] for r in articles) for key in ('raw','plain','deflate','zstd')]
        report.append(f'| {name} | {raw/plain:.2f}× | {raw/deflate:.2f}× | {raw/zstd:.2f}× | {100*(zstd/deflate-1):+.2f}% |')
    report+=['','精確分項 bytes、個別配置 NMSE、完整 Pareto 集合及所有失敗配置位於 dev.md 與 holdout.md。'
             '獨立四篇文章的 19 組率失真掃描見 independent-rd.json。各階段完整 predictions 在 samples CSV，涵蓋每個任務的分數與 bf16 分母。'
             '16k 壓測走真正的 compress()，另啟程序並以 model=None 初始化 decoder，檢查所有還原值與 hooks。'
             '留出集和 16k 壓測均限制 PyTorch allocator 為 30 GiB。以上為 H200 觀測，尚未直接量測 RTX 5090。','',
             f'Slurm 主要作業：採樣 1012724、PQ 1012732、PC allocation 1012778、匯出 1012819、留出集凍結 1012820、獨立篩選 1012826、第一輪 1012841（分片 11 由 1012878 產生）、第二輪 1012881（分片 14–15 由 1012973 產生）、聯合 RD 1012975、候選凍結 1012976、留出 {job}、16k 壓測 1012979、預先鎖定的備選對照 1013076、無損消融 1013100。日誌為logs/slurm/slurm-<job>_<shard>.out。']
    (DEST/'summary.md').write_text('\n'.join(report)+'\n')
    print('\n'.join(report[:8]))
if __name__=='__main__':main()
