# KVTC 延後提問實驗

Slurm 評測 job `1011434`。同一批 LongBench-v1 100 題，分別在原版及精簡模板的文章結尾切開。表內 Performance 為相對該模板完整 bf16 總分的百分比。峰值為 H200 上 PyTorch 的 max_memory_allocated（包含模型與同時載入的五組固定參數）。

完整 bf16、純 Kitty、純 MixKVQ 逐題結果直接重用。三個 KVTC 預算為每個 K/V 係數含 fp16 scale、offset 的編碼位元上限。新版本前 4 與後 128 個位置保留 bf16，舊量化對照僅保留最後 8 個位置為 bf16。所有量化組使用 DEFLATE 無損封裝，含封裝開銷的實際壓縮率按總 bytes 相除。

| 模板 | 配置 | 原始總分 | Performance | 壓縮率 | 段落檢索 /10 | codec 平均秒 | 全流程 平均 / 最大秒 | >60 秒 | 峰值 GiB |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| original_delayed | identity | 35.17 | 100.00% | 1.00× | 10.00 | — | — | — | — |
| original_delayed | full_kitty | 33.93 | 96.49% | 7.01× | 10.00 | 6.44 | — | — | — |
| original_delayed | full_mixkvq | 36.66 | 104.23% | 5.92× | 10.00 | 7.02 | — | — | — |
| original_delayed | kvtc_1 | 11.05 | 31.43% | 16.42× | 1.00 | 1.60 | 6.65 / 29.25 | 0 | 22.17 |
| original_delayed | kvtc_2 | 28.10 | 79.89% | 8.29× | 9.00 | 1.91 | 7.14 / 29.35 | 0 | 22.17 |
| original_delayed | kvtc_4 | 36.30 | 103.21% | 4.29× | 10.00 | 3.11 | 8.45 / 30.97 | 0 | 22.17 |
| original_delayed | kvtc_kitty | 36.49 | 103.75% | 6.75× | 10.00 | 2.48 | 7.64 / 30.76 | 0 | 22.17 |
| original_delayed | kvtc_mix | 36.24 | 103.04% | 5.72× | 10.00 | 2.71 | 7.89 / 30.81 | 0 | 22.17 |
| delayed | identity | 42.05 | 100.00% | 1.00× | 10.00 | — | — | — | — |
| delayed | full_kitty | 40.62 | 96.60% | 7.01× | 10.00 | 6.43 | — | — | — |
| delayed | full_mixkvq | 40.99 | 97.48% | 5.92× | 10.00 | 7.01 | — | — | — |
| delayed | kvtc_1 | 17.57 | 41.79% | 16.41× | 1.00 | 1.60 | 6.37 / 28.95 | 0 | 22.14 |
| delayed | kvtc_2 | 30.00 | 71.36% | 8.28× | 10.00 | 1.90 | 6.81 / 29.16 | 0 | 22.14 |
| delayed | kvtc_4 | 38.55 | 91.70% | 4.29× | 10.00 | 3.11 | 8.11 / 30.83 | 0 | 22.14 |
| delayed | kvtc_kitty | 41.05 | 97.64% | 6.74× | 10.00 | 2.47 | 7.36 / 30.63 | 0 | 22.14 |
| delayed | kvtc_mix | 42.15 | 100.25% | 5.72× | 10.00 | 2.70 | 7.70 / 31.08 | 0 | 22.14 |

同題對照的 Performance 差值，以百分點表示。95% 區間使用任務分層配對 bootstrap 10,000 次。

| 模板 | 比較 | 差值 | 95% 區間 |
|---|---|---:|---:|
| original_delayed | kvtc_1 − identity | -68.57 | [-75.43, -60.35] |
| original_delayed | kvtc_2 − identity | -20.11 | [-30.47, -8.42] |
| original_delayed | kvtc_4 − identity | +3.21 | [+0.26, +6.79] |
| original_delayed | kvtc_kitty − full_kitty | +7.26 | [-4.74, +18.44] |
| original_delayed | kvtc_mix − full_mixkvq | -1.19 | [-9.73, +6.58] |
| delayed | kvtc_1 − identity | -58.21 | [-64.63, -50.55] |
| delayed | kvtc_2 − identity | -28.64 | [-35.41, -21.21] |
| delayed | kvtc_4 − identity | -8.30 | [-16.02, -1.03] |
| delayed | kvtc_kitty − full_kitty | +1.04 | [-4.63, +7.04] |
| delayed | kvtc_mix − full_mixkvq | +2.77 | [-1.88, +7.87] |

兩模板壓縮前綴均在 4096–16384 的共同子集有 98 題。

| 配置 | 原版 Performance | 精簡 Performance |
|---|---:|---:|
| identity | 100.00% | 100.00% |
| full_kitty | 96.38% | 96.57% |
| full_mixkvq | 104.35% | 97.40% |
| kvtc_1 | 31.97% | 41.19% |
| kvtc_2 | 78.89% | 69.64% |
| kvtc_4 | 102.78% | 91.50% |
| kvtc_kitty | 103.86% | 97.57% |
| kvtc_mix | 103.13% | 100.26% |

五個新配置依兩模板皆達 95 後，以原版壓縮率排名：kvtc_kitty、kvtc_mix。

逐題分數、生成文字、大小與計時位於 `/work/asciibase64/edgeai-kv/kvtc/1011434`。

含既有對照的本地最高合格壓縮率：full_kitty，7.01×。兩項排名只使用本地品質門檻與壓縮率；另看逐題超時欄，耗時來自 H200。

實際產生結果的 Slurm jobs：1011434、1011534。
