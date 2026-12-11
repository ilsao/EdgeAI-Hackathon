# Qwen3-8B KV Cache 壓縮黑客松

## 上傳提交檔

要提交 **`plus3_fast`**，請將同一列的兩個檔案一起上傳，保留檔名。根目錄的 `compress.py` 與 `assets.pt` 是早期 CompressKV 基準。

| 提交版本 | 程式 | 固定參數 |
| --- | --- | --- |
| 保守版 · `plus3_fast` | [compress.py](highrate/submissions/conservative/compress.py) | [assets.pt](highrate/submissions/conservative/assets.pt) |
| 競爭版 · `pq4_155` | [compress.py](highrate/submissions/competitive/compress.py) | [assets.pt](highrate/submissions/competitive/assets.pt) |
| 極限版 · `pluspq_115` | [compress.py](highrate/submissions/extreme/compress.py) | [assets.pt](highrate/submissions/extreme/assets.pt) |

各版本的實測壓縮率、不同留出集的 Performance 與逾時紀錄見[提交結果](bench/highrate/results/submissions.md)。核對上傳檔可以使用[最終 SHA-256 清單](bench/highrate/results/final-submissions.json)。

## 查結果與重跑實驗

| 目的 | 入口 |
| --- | --- |
| 比較壓縮率、Performance 與耗時 | [Pareto 圖](bench/highrate/results/pareto.pdf) · [開發集](bench/highrate/results/dev.md) · [留出 A](bench/highrate/results/holdout.md) · [留出 B](bench/highrate/results/confirmation.md) · [留出 C](bench/highrate/results/audit.md) |
| 重現高壓縮率實驗 | [校準、選模與評測流程](bench/highrate/RESEARCH.md) · [實驗版本](highrate/variants/) · [編碼器範本](highrate/template/) · [各階段凍結候選](highrate/candidates/) |
| 回查早期方法 | [基準與實驗報告索引](bench/README.md) · [校準版本](calibration_variants/) · [診斷對照](diagnostic_submissions/) · [Zstd 研究版本](research_submissions/) |
| 提交 Slurm 作業與查日誌 | [競賽與叢集指引](AGENTS.md) · [sbatch 腳本](bench/job.sbatch) · [本機作業日誌](logs/slurm/) |

從專案根目錄使用 `bench/job.sbatch` 提交。以 Job ID 查 `logs/slurm/slurm-<job>_<shard>.out`；模型、測資與評測分片位於共享目錄 `$KV_WORK`（預設 `/work/$USER/edgeai-kv`）。
