"""Summarize the seven paired original-delayed LongBench experiments."""
import argparse
import json
import os
from pathlib import Path
import numpy as np

from full_positions_report import load_rows

def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('transforms')
    parser.add_argument('entropy')
    args=parser.parse_args()
    bench=Path(__file__).resolve().parent
    work=Path(os.environ['KV_WORK'])
    ids=[x['id'] for x in json.loads((bench/'samples.json').read_text())]
    def read(path):
        return load_rows(work/path,'original_delayed',ids)
    base=read('razor_stack/1012319')
    transform=read('guard_transforms/'+args.transforms)
    entropy=read('guard_entropy/'+args.entropy)
    for b,t,e in zip(base,transform,entropy,strict=True):
        assert all(b[k]==t[k]==e[k] for k in ('id','cut','raw'))
        assert b['ref_score']==t['ref_score']
    arms={'razor_guarded':base,**dict.fromkeys(('guard_align','guard_delta','guard_mini','guard_jolt'),transform),
          **dict.fromkeys(('zstd','field_zstd','field_ans'),entropy)}
    names={'razor_guarded':'razor_guarded','guard_align':'AlignPred-style','guard_delta':'DeltaKV-style',
           'guard_mini':'MiniCache-style','guard_jolt':'JoLT-style residual','zstd':'Zstd',
           'field_zstd':'Field-wise Zstd','field_ans':'Field-wise rANS'}
    ref=np.array([b['ref_score'] for b in base])
    bs=np.array([b['razor_guarded']['score'] for b in base])
    raw=sum(b['raw'] for b in base)
    groups={}
    for i,b in enumerate(base):
        groups.setdefault(b['task'],[]).append(i)
    rng=np.random.default_rng(42)
    draws=np.concatenate([rng.choice(v,(10000,len(v))) for v in groups.values()],axis=1)
    lines=['# razor_guarded 的七組延伸實驗','','相同原版 LongBench-v1 100 題，文章前綴先壓縮，跨程序還原後再送入後綴。完整 bf16 為共同分母。','',
           '| 方法 | 壓縮率 | Performance | 與基準差（百分點，95% 配對區間） | 與基準答案逐字相同 /100 | 段落檢索 /10 | H200 平均 / 最長秒 | 超過 60 秒 |','|---|---:|---:|---:|---:|---:|---:|---:|']
    for a,rows in arms.items():
        records=[r[a] for r in rows]
        ratio=raw/sum(x['bytes'] for x in records)
        scores=np.array([x['score'] for x in records])
        delta=scores-bs
        lo,hi=np.percentile(100*delta[draws].sum(1)/ref[draws].sum(1),[2.5,97.5])
        match=sum(b['razor_guarded']['prediction']==x['prediction'] for b,x in zip(base,records,strict=True))
        retrieval=sum(x['score'] for x,b in zip(records,base,strict=True) if b['task'].startswith('passage_retrieval'))
        times=np.array([x['total_s'] for x in records])
        lines.append(f'| {names[a]} | {ratio:.2f}× | {100*scores.sum()/ref.sum():.2f}% | {100*delta.sum()/ref.sum():+.2f} [{lo:+.2f}, {hi:+.2f}] | {match} | {retrieval:.2f} | {times.mean():.2f} / {times.max():.2f} | {sum(times>60)} |')
    lines+=['','## 實驗配置','',
        '- 三種熵編碼共用 guarded 數值步驟，替換最後的 DEFLATE。Zstd level 1 對串接欄位建立一個 frame；分欄版依 K/V、欄位、列內 byte offset 分流；rANS 為每流 12-bit 頻率表的 0 階 byte rANS。三組都允許編碼膨脹時原樣儲存。表頭、碼表與所有欄位均計入 torch.save 大小，每筆跨程序逐欄位核對 SHA-256 並各自生成答案。CacheGen 原作使用算術編碼。[CacheGen](https://arxiv.org/abs/2310.07240)',
        '- AlignPred-style 以每個 head 第一個稠密頁作固定參考，每 8 通道求正交 Procrustes 對齊到內頁平均，bf16 旋轉矩陣隨包保存，guarded 編碼預測殘差。[AlignPred](https://arxiv.org/abs/2610.17970)',
        '- MiniCache-style 在深半部相鄰層中，對保留全文且 Razor head 類型相符的配對共享球面中點方向，另存目標範數及角度差最大的 5% 向量。其他 head 照原配置編碼。[MiniCache](https://arxiv.org/abs/2405.14366)',
        '- DeltaKV-style 以首末各 32 個稠密位置為可還原 anchor，逐 head、逐 K/V 各自選餘弦最相近的位置，保存索引並用 guarded 編碼 inter-token 殘差。[DeltaKV](https://arxiv.org/abs/2602.08005v1)',
        '- JoLT-style 在 guarded 已重建的 V 內頁中取各 head 殘差能量最高的約 1/8 頁，使用固定符號 Hadamard 旋轉及 INT2 殘差補正。K 沿用 guarded。[JoLT](https://arxiv.org/abs/2607.12550)',
        '',f'Slurm 有損作業 {args.transforms}，熵編碼作業 {args.entropy}，兩者各 16 個分片。基準直接重用 1012319。時間含 prefill、實際 codec、檔案序列化與 greedy 生成，排除額外研究驗證。熵編碼使用本地 libzstd 與自編 rANS 原生後端，官方離線環境的外部函式庫與允許載入條件尚未驗證。']
    report='\n'.join(lines)+'\n'
    (bench/'guard-extensions-results.md').write_text(report)
    print(report)

if __name__=='__main__':
    main()
