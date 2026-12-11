# xKV、PuzzleKV、RazorAttention 延後提問對照

固定同一批 LongBench-v1 100 題，使用原版與精簡模板，都是先壓縮文章、跨程序還原後才詢問。完整 bf16 及全位置 Kitty 直接重用歷史逐題資料。新配置均以 bf16 保存浮點因子或 KV，RazorAttention + Kitty 對保留 KV 額外量化，四組均有 DEFLATE level 1 無損封裝。

- xKV 每四層沿特徵軸聯合分解，K 使用 pre-RoPE 座標，V 直接分解。K/V rank 384/576。使用固定種子的隨機化截斷 SVD、16 個額外方向及一次 power iteration。解碼前整段重建。[xKV](https://arxiv.org/abs/2503.18893)
- PuzzleKV 每層每個 head 各自分 32-token page，K/V rank 16/14。以 32×32 Gram 矩陣取主子空間。第一頁、最近完整頁與末尾未滿頁保留 bf16，K 在 post-RoPE 座標分解。解碼前整段重建。[PuzzleKV](https://arxiv.org/abs/2608.23843)
- 兩個 Razor 組共用 retrieval mask（77/288 KV heads）。合成探測使用固定 seed 42，2500 個不同隨機 token 重複四次，取 induction 前 14% 或 echo 前 1% 的 query heads，同 GQA 群組只要有一個入選即保留該 KV head 全文。其餘保留開頭 4 個、最近 max(4000,⌊S/5⌋) 個，並儲存中段平均 K/V。還原時複製補償向量，使標準 softmax 等價於論文式 (5) 的 multiplicity。因此儲存節省可以計量，解碼時仍使用完整長度的 KV。[RazorAttention](https://arxiv.org/abs/2407.15891)
- Kitty 使用已凍結的每頁 16 個 INT4、112 個 INT2 K 通道，V 為 INT2，保留序列末 8 個位置使用 bf16。

| 模板 | 配置 | 得分總和 | Performance | 壓縮率 | 段落檢索 /10 | codec 平均秒 | 全流程平均 / 最大秒 | >60 秒 | peak GiB |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| original_delayed | 完整 bf16 | 35.17 | 100.00% | 1.00× | 10.00 | — | — | — | — |
| original_delayed | 全位置純 Kitty | 33.93 | 96.49% | 7.01× | 10.00 | 6.44 | — | — | — |
| original_delayed | xKV | 27.05 | 76.93% | 7.37× | 6.67 | 3.01 | 8.28 / 31.18 | 0 | 21.97 |
| original_delayed | PuzzleKV | 34.20 | 97.24% | 2.09× | 10.00 | 10.44 | 16.03 / 38.75 | 0 | 21.97 |
| original_delayed | RazorAttention | 37.49 | 106.60% | 2.18× | 10.00 | 7.09 | 12.65 / 35.42 | 0 | 21.97 |
| original_delayed | RazorAttention + Kitty | 32.66 | 92.86% | 12.22× | 9.00 | 3.79 | 8.78 / 31.34 | 0 | 21.97 |
| delayed | 完整 bf16 | 42.05 | 100.00% | 1.00× | 10.00 | — | — | — | — |
| delayed | 全位置純 Kitty | 40.62 | 96.60% | 7.01× | 10.00 | 6.43 | — | — | — |
| delayed | xKV | 21.36 | 50.79% | 7.36× | 4.50 | 3.00 | 8.13 / 30.51 | 0 | 21.96 |
| delayed | PuzzleKV | 41.58 | 98.89% | 2.09× | 10.00 | 10.41 | 15.85 / 38.50 | 0 | 21.97 |
| delayed | RazorAttention | 41.50 | 98.70% | 2.18× | 10.00 | 7.07 | 12.42 / 34.83 | 0 | 21.96 |
| delayed | RazorAttention + Kitty | 41.63 | 99.02% | 12.21× | 10.00 | 3.78 | 8.48 / 30.78 | 0 | 21.97 |

配對 Performance 差值以百分點表示，95% 區間以任務分層 bootstrap 10,000 次估計。

| 模板 | 比較 | 差值 | 95% 區間 |
|---|---|---:|---:|
| original_delayed | RazorAttention + Kitty − RazorAttention | -13.73 | [-26.17, -1.19] |
| original_delayed | RazorAttention + Kitty − 全位置純 Kitty | -3.62 | [-15.44, +7.28] |
| original_delayed | xKV − 完整 bf16 | -23.07 | [-34.00, -11.25] |
| original_delayed | PuzzleKV − 完整 bf16 | -2.76 | [-8.42, +1.83] |
| delayed | RazorAttention + Kitty − RazorAttention | +0.31 | [-3.72, +4.59] |
| delayed | RazorAttention + Kitty − 全位置純 Kitty | +2.41 | [-2.99, +8.50] |
| delayed | xKV − 完整 bf16 | -49.21 | [-55.40, -43.29] |
| delayed | PuzzleKV − 完整 bf16 | -1.11 | [-6.59, +4.09] |

兩種模板的壓縮前綴皆在 4k–16k 的共同子集有 98 題。

| 配置 | 原版 Performance | 精簡 Performance |
|---|---:|---:|
| 完整 bf16 | 100.00% | 100.00% |
| 全位置純 Kitty | 96.38% | 96.57% |
| xKV | 76.25% | 49.22% |
| PuzzleKV | 97.16% | 97.13% |
| RazorAttention | 106.79% | 98.66% |
| RazorAttention + Kitty | 92.65% | 99.06% |

兩模板皆達 95 的配置依原版壓縮率排序：全位置純 Kitty、RazorAttention、PuzzleKV、完整 bf16。

Slurm 評測作業：1011946。逐題資料：`/work/asciibase64/edgeai-kv/papers/1011946`。
