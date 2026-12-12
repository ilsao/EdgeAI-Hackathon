# Neural-assisted KV compression 的凍結驗證

使用原版 LongBench-v1，先對文章執行 prefill 與壓縮，再於獨立程序還原 KV 並完整 greedy 生成。最終 B、C 各 100 題。每篇文章的驗證程序先還原四個配置，之後才開啟問題檔案。兩批過去曾用於其他方法的研究，本輪在候選凍結後才測量兩個 neural 配置。

| 凍結配置 | 98 題開發（倍率 / P） | B（倍率 / P） | C（倍率 / P） | B+C（倍率 / P） | B+C 檢索 |
|---|---:|---:|---:|---:|---:|
| plus3_fast（15%） | 31.46× / 107.16% | 31.38× / 95.08% | 31.37× / 94.53% | 31.38× / 94.81% | 20/20 |
| 10%，無 restoration | 46.52× / 88.40% | 46.36× / 79.90% | 46.36× / 94.06% | 46.36× / 86.90% | 15/20 |
| 10% + RestoreKV（BF16） | 45.46× / 106.43% | 45.25× / 87.32% | 45.25× / 93.89% | 45.25× / 90.57% | 16/20 |
| 10% + RestoreKV（INT4） | 46.49× / 106.37% | 46.33× / 89.14% | 46.33× / 90.21% | 46.33× / 89.66% | 16/20 |

## 儲存成本與回答品質

- 10% + RestoreKV（BF16） 在相同 10% retention 下增加 +3.67 個百分點，配對 bootstrap 95% 區間 [-5.33, 12.84]。逐題較佳 / 同分 / 較差為 48 / 103 / 49。相對 plus3_fast 的差異為 -4.24 個百分點，區間 [-12.38, 3.96]。
- 原始 273,116,381,184 bytes 經 10% + RestoreKV（BF16） 編碼為 6,036,060,584 bytes，restore 欄位每篇平均 966,753 bytes。固定 assets 41.82 MiB。
- 10% + RestoreKV（INT4） 在相同 10% retention 下增加 +2.76 個百分點，配對 bootstrap 95% 區間 [-6.98, 12.15]。逐題較佳 / 同分 / 較差為 49 / 100 / 51。相對 plus3_fast 的差異為 -5.14 個百分點，區間 [-13.77, 3.35]。
- 原始 273,116,381,184 bytes 經 10% + RestoreKV（INT4） 編碼為 5,895,035,336 bytes，restore 欄位每篇平均 261,155 bytes。固定 assets 41.82 MiB。
- 10% + RestoreKV（BF16） 對 10%，無 restoration 的任務原始得分差，增加最多為 musique +2.56, triviaqa +1.00, passage_retrieval_zh +1.00；減少最多為 multifieldqa_en -0.99, 2wikimqa -0.92, lcc -0.41。
- 10% + RestoreKV（BF16） 對 plus3_fast（15%） 的任務原始得分差，增加最多為 trec +2.00, 2wikimqa +1.08, triviaqa +1.00；減少最多為 passage_retrieval_zh -3.00, hotpotqa -1.82, passage_retrieval_en -1.00。

## 時間與記憶體

| 配置 | 壓縮 / 還原平均秒 | 完整流程平均 / P95 / 最大秒 | >60 秒 | GPU / CPU 峰值 GiB |
|---|---:|---:|---:|---:|
| plus3_fast（15%） | 2.94 / 0.33 | 11.07 / 33.21 / 59.13 | 0 | 20.44 / 5.92 |
| 10%，無 restoration | 2.84 / 0.20 | 10.13 / 30.66 / 52.02 | 0 | 20.44 / 5.92 |
| 10% + RestoreKV（BF16） | 3.09 / 0.22 | 10.52 / 31.16 / 52.14 | 0 | 20.44 / 5.92 |
| 10% + RestoreKV（INT4） | 3.05 / 0.21 | 10.52 / 31.22 / 52.14 | 0 | 20.44 / 5.92 |

CPU RSS 包含驗證器暫存四個配置的 BF16 buffers 與前序作業的高水位。GPU 為 PyTorch allocated 峰值。RTX 5090 尚未實測。驗證額外的 CPU 暫存傳輸與逐題隔離模型載入未計入方法耗時。所有固定 assets、時間與記憶體可見各報告的 metrics.json。

位元平面 zlib 在三篇文章的 91,903,847 bytes 增至 92,343,399 bytes。還原張量與三題完整生成結果完全相同，最後沿用分欄 zlib。

本輪 Slurm 累計 5.845 H200 GPU-hours，包含失敗、重新排程及隔離驗證。未在本地訓練，用的是作者預訓練 checkpoint。各 Job ID、配置、時間及日誌路徑見 [Slurm ledger](slurm.json)。

## 階段判定

24 題 pilot 通過後，98 題開發驗證亦通過。10% original INT3 加 BF16 restoration 的訓練外收益在 98 題達 +18.03 個百分點（相對相同選位規則和總額度的 10% INT3 對照）。同題 INT3 保留了 restoration 的收益，沒有啟動量化感知 fine-tuning。15% 的 BF16 原文 eviction-only 對照在 pilot 比同樣選位的 INT3 低 9.23 個百分點，未觸發針對原文反量化誤差的 neural residual 訓練。

凍結的 BF16-restoration 主候選合併驗證低於本輪最終數值門檻。外部 checkpoint 的 CC BY-NC 4.0 授權適用性、合成 KV 的競賽認定，以及 RTX 5090 的實際時間與記憶體均尚待確認。正式提交維持 No-Go，保留現有 plus3_fast 作為合法候選。正式隱藏集成績未知。

逐題、逐任務、配對區間與配置 SHA-256 收在 [200 題完整結果](validation/report.md) 同目錄。另見 [24 題所有配置](refine/report.md)、[98 題完整結果](development/report.md)、[Pareto 圖](pareto.pdf)、[嚴格驗證與歷史基準檢查](audit.json) 及 [重現步驟](../README.md)。
