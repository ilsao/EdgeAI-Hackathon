# 全位置 Kitty 與 MixKVQ

Slurm Job `1006220`。四組沿用相同 LongBench 100 題、各任務指標和生成上限。完整 bf16 參考、兩個全位置組與 5% MixKVQ 對照均重新計算。5% Kitty 對照取自上一輪。

採用專案已凍結的量化設定。每頁 64 個位置，每個 K head 的 128 個通道中，Kitty 使用 16 個 INT4 與 112 個 INT2；MixKVQ 使用 6 個 bf16、38 個 INT4 與 84 個 INT2。兩者的 V 都用 INT2，最後 8 個位置的 K/V 都保留 bf16。全位置組按原順序編碼所有位置，每四層分塊以 DEFLATE level 1 無損封裝。每題皆檢查還原的 36 層 K/V 尺寸。

Performance 為相對該條件完整 bf16 的得分百分比。壓縮率用原始 KV 總 bytes 除以 torch.save 封裝物件總 bytes。耗時為 H200 上有同步的 compress 與 decompress 時間總和，列為各條件 100 題的平均及最大值。

| 條件 | 版本 | 參考總分 | 版本總分 | Performance | 壓縮率 | 平均 / 最大 codec 秒 |
|---|---|---:|---:|---:|---:|---:|
| original | 全位置 Kitty | 35.31 | 36.05 | 102.10% | 7.01× | 6.53 / 10.75 |
| original | 全位置 MixKVQ | 35.31 | 36.58 | 103.60% | 5.92× | 7.13 / 11.60 |
| original | 5% Kitty | 35.31 | 33.60 | 95.16% | 127.33× | — |
| original | 5% MixKVQ | 35.31 | 35.61 | 100.86% | 109.18× | 0.45 / 0.74 |
| original_delayed | 全位置 Kitty | 35.17 | 33.93 | 96.49% | 7.01× | 6.44 / 10.68 |
| original_delayed | 全位置 MixKVQ | 35.17 | 36.66 | 104.23% | 5.92× | 7.02 / 11.51 |
| original_delayed | 5% Kitty | 35.17 | 14.90 | 42.36% | 127.14× | — |
| original_delayed | 5% MixKVQ | 35.17 | 16.06 | 45.68% | 109.09× | 0.44 / 0.73 |
| compact | 全位置 Kitty | 41.76 | 40.20 | 96.28% | 7.01× | 6.52 / 10.66 |
| compact | 全位置 MixKVQ | 41.76 | 40.33 | 96.59% | 5.92× | 7.11 / 11.57 |
| compact | 5% Kitty | 41.76 | 36.31 | 86.95% | 127.29× | — |
| compact | 5% MixKVQ | 41.76 | 38.30 | 91.73% | 109.17× | 0.45 / 0.73 |
| delayed | 全位置 Kitty | 42.05 | 40.62 | 96.60% | 7.01× | 6.43 / 10.64 |
| delayed | 全位置 MixKVQ | 42.05 | 40.99 | 97.48% | 5.92× | 7.01 / 11.46 |
| delayed | 5% Kitty | 42.05 | 20.64 | 49.09% | 127.12× | — |
| delayed | 5% MixKVQ | 42.05 | 21.41 | 50.93% | 109.07× | 0.44 / 0.72 |

中英文段落檢索合計 10 題的原始總分，滿分為 10。

| 條件 | 完整 bf16 | 全位置 Kitty | 全位置 MixKVQ | 5% Kitty | 5% MixKVQ |
|---|---:|---:|---:|---:|---:|
| original | 10.00 | 10.00 | 10.00 | 10.00 | 10.00 |
| original_delayed | 10.00 | 10.00 | 10.00 | 0.00 | 0.00 |
| compact | 10.00 | 10.00 | 10.00 | 9.00 | 10.00 |
| delayed | 10.00 | 10.00 | 10.00 | 0.00 | 0.00 |

各題輸出與得分位於 `/work/asciibase64/edgeai-kv/prompt-audit/1006220`。

同題配對的 Performance 差值（百分點）。區間以任務分層 bootstrap 10,000 次估計。

| 條件 | 比較 | 差值 | 95% 區間 |
|---|---|---:|---:|
| original | 全位置 Kitty − 5% Kitty | +6.94 | [-3.50, +16.72] |
| original | 全位置 MixKVQ − 5% MixKVQ | +2.74 | [-9.21, +13.41] |
| original | 全位置 MixKVQ − 全位置 Kitty | +1.50 | [-9.54, +11.26] |
| original_delayed | 全位置 Kitty − 5% Kitty | +54.13 | [+42.86, +66.20] |
| original_delayed | 全位置 MixKVQ − 5% MixKVQ | +58.55 | [+48.00, +69.88] |
| original_delayed | 全位置 MixKVQ − 全位置 Kitty | +7.74 | [-4.39, +19.90] |
| compact | 全位置 Kitty − 5% Kitty | +9.33 | [+3.88, +15.69] |
| compact | 全位置 MixKVQ − 5% MixKVQ | +4.86 | [+0.53, +9.99] |
| compact | 全位置 MixKVQ − 全位置 Kitty | +0.31 | [-0.68, +1.31] |
| delayed | 全位置 Kitty − 5% Kitty | +47.51 | [+39.82, +55.13] |
| delayed | 全位置 MixKVQ − 5% MixKVQ | +46.55 | [+38.97, +54.29] |
| delayed | 全位置 MixKVQ − 全位置 Kitty | +0.87 | [-2.50, +3.99] |
