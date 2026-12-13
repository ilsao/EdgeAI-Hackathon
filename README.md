# Qwen3-8B KV Cache 壓縮黑客松

## 聯合量化與淘汰 · v13_r180 對照

**未知提問時機時，優先考慮 [asp_keel](highrate/submissions/asp_keel/)**。624 題延後提問與 v13 全部逐字相同，壓縮率由 180.41× 增至 197.79×。[asp_zephyr](highrate/submissions/asp_zephyr/) 依預先規則在這組以 264.64×、97.9453% 勝出，較 v13 低 0.0136 個百分點，但其後的 422 題新文章與新列僅 94.57%，v13 和 Keel 為 95.18%。200 題代理盲測的精確命中也從 84 降至 75。

若壓縮前能看到完整提問，且解碼前裁掉末列再重播，Keel 和 Zephyr 在英文 LongBench 156 題均為 **424.37×、100.0037%**。同一解碼條件的短答代理 600 題為 **1,524.29×、EM Performance 100%**，BF16 和候選各命中 306 題。延後提問時 Keel 和 v13 的 EM Performance 均為 87.17%。[改為沿用 prefill 預測](bench/astra/results/compatibility/report.md)時，英文 LongBench 上兩版為 97.10%，落後 v13 的 98.54%，超出容差。尚未提交 OJ，也未在 RTX 5090 上實測。

[交付說明與比較](bench/astra/README.md) · [完整數字](bench/astra/results/overview/report.md) · [離線互動圖表](bench/astra/results/panels/index.html) · [原作者評測](bench/astra/compare.md) · [數學推導](bench/astra/method.md) · [十版組合上界](bench/astra/bounds.html) · [作業與重現](bench/astra/jobs.md)

## OJ 代理評測與壓縮器比較

主要對照改為已通過 OJ 的 [v13_r180](bench/v13/README.md)。[同題比較](bench/oj_proxy/README.md)檢查提問時機、評分方式與 BF16 答對題的保留率。[先前的量化與淘汰實驗](bench/tradeoff/README.md)保留為歷史對照。

[v13_exact 提交檔](highrate/submissions/v13_exact/)在 956 題實測中全部保留 v13_r180 的 KV、遮罩與回答，每題封包均較小。600 題代理複驗由 180.26× 提高到 198.54×。原版和新版在這套代理的 EM Performance 都是 87.17%，英文 LongBench 156 題用相同提問流程時為 103.42%。[實驗限制及時間](bench/v13/README.md) · [離線互動圖表](bench/oj_proxy/results/index.html)

## 固定 LongBench v1 開發集與驗證集

[最終程式](highrate/submissions/final/compress.py)和[固定參數](highrate/submissions/final/assets.pt)取自封存版 `channelwise`。固定 640 題 LongBench v1 在還原後才提供指令和問題，測得 **174.75×、Performance 95.4959%**，0 題逾時。通過 95% 的競賽分數門檻，距離 96% 的本地目標仍差 0.5041 個百分點。僅做本地評測，沒有提交 OJ。

[實驗結果、方法和限制](bench/fixed/README.md) · [切分方式](bench/fixed/protocol.md) · [Slurm 作業和重現](bench/fixed/jobs.md)

## RULER 128 題跨資料集驗證

同一個 `final` 版本只壓縮文章與固定聊天開頭，還原後才加入任務與問題。13 個任務共 128 題測得 **174.93×、Performance 98.03%**。79 題檢索兩組都滿分，其餘 49 題的 Performance 為 **94.21%**。本次已移除 RULER 的教學範例，未依評測結果調整壓縮器。

[任務與長度分組、抽樣限制](bench/ruler/README.md) · [前綴核對](bench/ruler/results/audit.json) · [作業與重現](bench/ruler/jobs.md)

## 早期版本與不同測試集

早期 `records` 在另一組 400 題 LongBench 測得 104.60× 和 96.58%，其中留出 B 為 88.36%。開發曾接觸部分本地評測資料，歷史結果有選型偏差，不宜與上述固定清單直接比較。各版本需要同一列的兩個檔案。根目錄的 `compress.py` 與 `assets.pt` 是早期 CompressKV 基準。

| 提交版本 | 程式 | 固定參數 |
| --- | --- | --- |
| 重複記錄壓縮 · `records` | [compress.py](highrate/submissions/records/compress.py) | [assets.pt](highrate/submissions/records/assets.pt) |
| 原文章選位 · `agnostic100` | [compress.py](highrate/submissions/agnostic100/compress.py) | [assets.pt](highrate/submissions/agnostic100/assets.pt) |
| 保守版 · `plus3_fast` | [compress.py](highrate/submissions/conservative/compress.py) | [assets.pt](highrate/submissions/conservative/assets.pt) |
| 競爭版 · `pq4_155` | [compress.py](highrate/submissions/competitive/compress.py) | [assets.pt](highrate/submissions/competitive/assets.pt) |
| 極限版 · `pluspq_115` | [compress.py](highrate/submissions/extreme/compress.py) | [assets.pt](highrate/submissions/extreme/assets.pt) |

前兩個歷史版本的[測試結果與風險](bench/agnostic/results/REPORT.md)、[重跑方法](bench/agnostic/README.md)和[提交檔 SHA-256](bench/agnostic/results/metrics.json)均以還原後才收到問題的測試為準。

其餘三個歷史版本的實測壓縮率、不同留出集的 Performance 與逾時紀錄見[提交結果](bench/highrate/results/submissions.md)。核對上傳檔可以使用[最終 SHA-256 清單](bench/highrate/results/final-submissions.json)。

## 查結果與重跑實驗

| 目的 | 入口 |
| --- | --- |
| 比較壓縮率、Performance 與耗時 | [Pareto 圖](bench/highrate/results/pareto.pdf) · [開發集](bench/highrate/results/dev.md) · [留出 A](bench/highrate/results/holdout.md) · [留出 B](bench/highrate/results/confirmation.md) · [留出 C](bench/highrate/results/audit.md) |
| 重現高壓縮率實驗 | [校準、選模與評測流程](bench/highrate/RESEARCH.md) · [實驗版本](highrate/variants/) · [編碼器範本](highrate/template/) · [各階段凍結候選](highrate/candidates/) |
| 檢查 DCKV standalone 在 Qwen3-8B 的可行性 | [pilot、結果與重現流程](bench/dckv/README.md) |
| 比較 KVzip 五件組與可上傳的無損封裝 | [實驗配置與重跑方式](bench/kvzip_stack/README.md) · [完整開發與留出評測](bench/kvzip_stack/results/REPORT.md) |
| 回查早期方法 | [基準與實驗報告索引](bench/README.md) · [校準版本](calibration_variants/) · [診斷對照](diagnostic_submissions/) · [Zstd 研究版本](research_submissions/) |
| 提交 Slurm 作業與查日誌 | [競賽與叢集指引](AGENTS.md) · [sbatch 腳本](bench/job.sbatch) · [本機作業日誌](logs/slurm/) |

從專案根目錄提交作業。前兩個歷史版本使用 `bench/agnostic/job.sbatch`，其餘版本依各自說明使用 `bench/job.sbatch` 等腳本。以 Job ID 查 `logs/slurm/slurm-<job>_<shard>.out`；模型、測資與評測分片位於共享目錄 `$KV_WORK`（預設 `/work/$USER/edgeai-kv`）。
