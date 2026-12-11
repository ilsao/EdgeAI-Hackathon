# razor_guarded 的七組延伸實驗

相同原版 LongBench-v1 100 題，文章前綴先壓縮，跨程序還原後再送入後綴。完整 bf16 為共同分母。

| 方法 | 壓縮率 | Performance | 與基準差（百分點，95% 配對區間） | 與基準答案逐字相同 /100 | 段落檢索 /10 | H200 平均 / 最長秒 | 超過 60 秒 |
|---|---:|---:|---:|---:|---:|---:|---:|
| razor_guarded | 11.96× | 99.18% | +0.00 [+0.00, +0.00] | 100 | 10.00 | 10.54 / 32.55 | 0 |
| AlignPred-style | 11.84× | 90.68% | -8.50 [-19.06, +1.04] | 27 | 10.00 | 11.37 / 33.33 | 0 |
| DeltaKV-style | 11.75× | 99.92% | +0.75 [-9.27, +11.17] | 29 | 10.00 | 11.25 / 33.34 | 0 |
| MiniCache-style | 12.70× | 73.18% | -25.99 [-41.59, -11.36] | 14 | 8.00 | 10.90 / 32.91 | 0 |
| JoLT-style residual | 11.35× | 96.31% | -2.86 [-8.87, +0.43] | 52 | 10.00 | 12.42 / 34.60 | 0 |
| Zstd | 11.90× | 99.18% | +0.00 [+0.00, +0.00] | 100 | 10.00 | 6.96 / 28.74 | 0 |
| Field-wise Zstd | 13.73× | 99.18% | +0.00 [+0.00, +0.00] | 100 | 10.00 | 6.53 / 28.28 | 0 |
| Field-wise rANS | 12.06× | 99.18% | +0.00 [+0.00, +0.00] | 100 | 10.00 | 7.11 / 28.65 | 0 |

## 實驗配置

- 三種熵編碼共用 guarded 數值步驟，替換最後的 DEFLATE。Zstd level 1 對串接欄位建立一個 frame；分欄版依 K/V、欄位、列內 byte offset 分流；rANS 為每流 12-bit 頻率表的 0 階 byte rANS。三組都允許編碼膨脹時原樣儲存。表頭、碼表與所有欄位均計入 torch.save 大小，每筆跨程序逐欄位核對 SHA-256 並各自生成答案。CacheGen 原作使用算術編碼。[CacheGen](https://arxiv.org/abs/2310.07240)
- AlignPred-style 以每個 head 第一個稠密頁作固定參考，每 8 通道求正交 Procrustes 對齊到內頁平均，bf16 旋轉矩陣隨包保存，guarded 編碼預測殘差。[AlignPred](https://arxiv.org/abs/2610.17970)
- MiniCache-style 在深半部相鄰層中，對保留全文且 Razor head 類型相符的配對共享球面中點方向，另存目標範數及角度差最大的 5% 向量。其他 head 照原配置編碼。[MiniCache](https://arxiv.org/abs/2405.14366)
- DeltaKV-style 以首末各 32 個稠密位置為可還原 anchor，逐 head、逐 K/V 各自選餘弦最相近的位置，保存索引並用 guarded 編碼 inter-token 殘差。[DeltaKV](https://arxiv.org/abs/2602.08005v1)
- JoLT-style 在 guarded 已重建的 V 內頁中取各 head 殘差能量最高的約 1/8 頁，使用固定符號 Hadamard 旋轉及 INT2 殘差補正。K 沿用 guarded。[JoLT](https://arxiv.org/abs/2607.12550)

Slurm 有損作業 1012583，熵編碼作業 1012605，兩者各 16 個分片。基準直接重用 1012319。時間含 prefill、實際 codec、檔案序列化與 greedy 生成，排除額外研究驗證。熵編碼使用本地 libzstd 與自編 rANS 原生後端，官方離線環境的外部函式庫與允許載入條件尚未驗證。
