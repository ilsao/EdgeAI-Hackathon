# Qwen3-8B KV Cache 壓縮黑客松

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
