# RazorAttention 組合實驗

同一批 LongBench-v1 100 題，使用原版模板。在文章結尾切開前綴，壓縮、序列化、另啟程序還原後才輸入後綴。77/288 個 retrieval heads 保留全文，其餘保留前 4 個與最近 max(4000, ⌊S/5⌋) 個位置。省略的中段以平均 K/V 補償，還原時按原長度複製。

- MixKVQ 使用文章前綴最後 32 個 queries，按原始 GQA head 分組計分。每頁 64 個位置，K 有 6 個 bf16、38 個 INT4、84 個 INT2 通道，V 為 INT2，最後 8 個位置保留 bf16。
- PuzzleKV 將保留序列分成 32-token 頁。第一頁、最後一個完整頁及尾端不足一頁的部分保留 bf16。其餘頁對 post-RoPE K 和 V 做低秩分解，rank 分別為 16 和 14。中段補償向量位於第一頁。

生成時固定使用 greedy decoding 並關閉 thinking。壓縮資料最後以 DEFLATE level 1 無損封裝。壓縮率以 bf16 總位元組除以 torch.save 後的總位元組計算。Performance 以相同題目的完整 bf16 總分為分母。

| 配置 | 得分總和 | Performance | 壓縮率 | 段落檢索 /10 |
|---|---:|---:|---:|---:|
| 完整 bf16 | 35.17 | 100.00% | 1.00× | 10.00 |
| 全位置 Kitty | 33.93 | 96.49% | 7.01× | 10.00 |
| 全位置 MixKVQ | 36.66 | 104.23% | 5.92× | 10.00 |
| 全位置 PuzzleKV | 34.20 | 97.24% | 2.09× | 10.00 |
| RazorAttention | 37.49 | 106.60% | 2.18× | 10.00 |
| RazorAttention + Kitty | 32.66 | 92.86% | 12.22× | 9.00 |
| RazorAttention + MixKVQ | 34.68 | 98.62% | 10.34× | 10.00 |
| RazorAttention + PuzzleKV | 33.77 | 96.02% | 3.67× | 10.00 |

同題 Performance 差值以百分點表示，95% 區間依任務分層 bootstrap 10,000 次。

| 比較 | 差值 | 95% 區間 |
|---|---:|---:|
| RazorAttention + MixKVQ − RazorAttention | -7.98 | [-17.09, +0.31] |
| RazorAttention + MixKVQ − RazorAttention + Kitty | +5.75 | [-3.40, +15.70] |
| RazorAttention + MixKVQ − 全位置 MixKVQ | -5.61 | [-12.27, +0.36] |
| RazorAttention + MixKVQ − 全位置 Kitty | +2.13 | [-9.15, +13.26] |
| RazorAttention + PuzzleKV − RazorAttention | -10.58 | [-20.77, -0.89] |
| RazorAttention + PuzzleKV − 全位置 PuzzleKV | -1.23 | [-9.41, +8.03] |
| RazorAttention + MixKVQ − RazorAttention + PuzzleKV | +2.60 | [-7.15, +12.88] |

| H200 作業 | codec 平均秒 | 全流程平均秒 | 全流程最大秒 | 超過 60 秒 | 峰值 GiB |
|---|---:|---:|---:|---:|---:|
| RazorAttention + MixKVQ (1012051) | 4.16 | 9.37 | 31.04 | 0/100 | 22.02 |
| RazorAttention + PuzzleKV (1012086) | 7.99 | 13.47 | 35.30 | 0/100 | 22.07 |

- RazorAttention + MixKVQ 逐題資料位於 `/work/asciibase64/edgeai-kv/razor_mixkvq/1012051/original_delayed`，日誌位於 `/home/asciibase64/EdgeAI/EdgeAI-Hackathon/logs/slurm/slurm-1012051_<0–15>.out`。
- RazorAttention + PuzzleKV 逐題資料位於 `/work/asciibase64/edgeai-kv/razor_puzzlekv/1012086/original_delayed`，日誌位於 `/home/asciibase64/EdgeAI/EdgeAI-Hackathon/logs/slurm/slurm-1012086_<0–15>.out`。
