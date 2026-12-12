# RULER 128 的 Slurm 作業

2026-12-12 在 `25a-lgn02` 用 `sinfo -a` 確認 `h200_256gpu`。全程使用 [job.sbatch](job.sbatch)，每個陣列元素預約 1 張 H200 和 8 個 CPU，名稱為 `test`。首輪 16 個分片分批排程，每個分片各跑 8 題。所有日誌位於 [logs/slurm](../../logs/slurm/)。

| Job ID | 執行內容 | 日誌檔名 |
| --- | --- | --- |
| 1019880 | 檢查欄位與共用提示 | `slurm-1019880_0.out` |
| 1019882 | 按任務核對共用提示 | `slurm-1019882_0.out` |
| 1019897 | 固定名單、分片、前後綴 | `slurm-1019897_0.out` |
| 1019902 | 配對評測與計分 | `slurm-1019902_<0–15>.out` |
| 1019917 | 檢查完整性、計算總分和信賴區間 | `slurm-1019917_0.out` |
| 1019931 | 比對 LongBench 雜湊、重新編碼前綴與驗算分數 | `slurm-1019931_0.out` |
| 1019976 | 統計首輪示範問句與任務標頭 | `slurm-1019976_0.out` |
| 1019978 | 移除示範後的長度檢查 | `slurm-1019978_0.out` |
| 1019984 | 嚴格版抽樣和 109 題前後綴比對 | `slurm-1019984_0.out` |
| 1019993 | 移除示範後重新推論 19 題，分為 7、6、6 題 | `slurm-1019993_<0–2>.out` |
| 1019996 | 嚴格版加總與信賴區間 | `slurm-1019996_0.out` |
| 1019997 | 嚴格版獨立核對與子群分析 | `slurm-1019997_0.out` |

[首輪資料](results/initial/)保留原始清單、統計和檢查結果。嚴格版的 [merge.py](merge.py) 按題號和每一個輸入欄位核對未受示範影響的 109 題。其餘 19 題全部用 1019993 的測量替換。逐題檔案的 `source_job` 與 `source_shard` 記載實際推論作業，`shard` 為重新跑全部 128 題時的規劃分片。

## 重現嚴格版全部 128 題

從專案根目錄執行。沿用本專案的離線 Qwen3-8B 模型和 Python 環境，分別放在 `$KV_WORK/model` 與 `$KV_WORK/env`。首次下載在可連網主機執行 [download.sh](download.sh)。它核對三個固定版本的 parquet 檔案，另裝 `pyarrow==21.0.0` 到評測資料夾，提交程式沒有這項依賴。

```bash
export KV_WORK=${KV_WORK:-/work/$USER/edgeai-kv}
mkdir -p logs/slurm
bash bench/ruler/download.sh
hostname
sinfo -a
squeue --all -u "$USER" -o '%i %T %M %o'
sbatch --parsable --array=0 bench/ruler/job.sbatch plan
```

等抽樣作業成功後，把第一行的 ID 換成本次的抽樣作業編號。先檢查這個專案沒有其他正在跑的 GPU 作業，再送出 16 個分片。每個階段僅接續成功的上一階段。

```bash
set -e
plan=1019984
cmp "$KV_WORK/ruler/$plan/plan.json" bench/ruler/results/plan.json
hostname
sinfo -a
squeue --all -u "$USER" -o '%i %T %M %o'
run=$(sbatch --parsable --array=0-15 bench/ruler/job.sbatch run "$plan")
echo "$run"
hostname
sinfo -a
summary=$(sbatch --parsable --array=0 --dependency=afterok:"$run" bench/ruler/job.sbatch summary "$run")
echo "$summary"
hostname
sinfo -a
audit=$(sbatch --parsable --array=0 --dependency=afterok:"$summary" bench/ruler/job.sbatch audit "$plan" "$run")
echo "$audit"
squeue -j "$run,$summary,$audit" -o '%i %T %M %R'
```

嚴格版清單的 SHA-256 是 `e9555f057d0efc5c6895b5692a817ebec3fef34aace7c74f6a96d7f188988154`。評測程式在每個階段比對清單和提交檔雜湊。分片統計存入 `$KV_WORK/ruler/$run/<shard>.json`。如重跑的統計與已保存的結果有別，新檔案會留在 `$KV_WORK/ruler/$run/`。逐題封包和生成字串只在作業暫存目錄內使用，分片結束時移除。

