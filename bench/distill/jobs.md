# 第二輪作業紀錄

所有作業在 `25a-lgn02` 確認使用 Slurm 後，以 `sbatch` 送至 `h200_256gpu` 分區。帳戶為 `ACD115198`，名稱均為 `test`。每個陣列元素一張 H200，以相依條件控制同時最多 16 張。日誌在 `logs/slurm/slurm-<Job ID>_<分片>.out`，單一分片的索引為 0。可用 `squeue -j 1017439` 及 `sacct -X -j 1017439` 查詢。

| Job ID | 分片 | 用途 |
| --- | --- | --- |
| 1017200、1017217 | 各 0–15 | 用未壓縮模型在合成資料的預測分布做比較，檢查保留門檻、尾端和最低額度 |
| 1017235 | 0–15 | 以取樣的重播 queries 估計量化誤差 |
| 1017256、1017274 | 各 0–15 | 第一次離線梯度訓練碰到 LSE strideH 錯誤，相依工作取消 |
| 1017277、1017293 | 各 0–15 | 採數學版 SDPA 反向傳播，訓練與比較各 head 的排序偏移量 |
| 1017318 | 0–15 | 量測重播校正與 4-bit 縮放量的組合 |
| 1017334、1017350 | 各 0–15 | 聯合訓練的推論張量無法保留供反向傳播，相依工作取消 |
| 1017351、1017368 | 各 0–15 | 複製成可用於反向傳播的張量後重跑聯合訓練，比較固定排序與校正參數 |
| 1017369 | 0–15 | 以新種子產生合成文章，沿用第一輪的 prose.py |
| 1017412、1017413 | 0–15、0 | 在 48 篇合成與程式碼材料做最後選擇，封裝固定資產 |
| 1017431、1017432 | 各 0 | 驗證 3 種長度、抽取全新 320 題 |
| 1017433、1017437 | 0–15、0 | 對封裝好的版本重跑合成診斷，核對資料與輸出 |
| 1017439、1017456 | 0–15、0 | LongBench v1 延後提問與統計 |
| 1017496、1017512 | 各 0–15 | 封存後只在自建資料檢查跨段注意力正規化的效果。沒有重跑 LongBench |

## 重現環境

從專案根目錄執行。使用專案現有的 `$KV_WORK`、模型、LongBench v1 本地資料和[原有歷史清單](../transfer/jobs.md)。`KV_WORK` 預設為 `/work/$USER/edgeai-kv`。先確認主機的 Slurm 分區與空餘配額。下列為使用既有固定檔和清單的重現指令。每個陣列須在前一個成功結束後執行。重做統計會更新 results/holdout.json。

```bash
hostname
sinfo -a
KV_PROFILE=distill python3 bench/transfer/freeze.py
sbatch --parsable --array=0 bench/distill/job.sbatch verify
sbatch --parsable --array=0-15 bench/distill/job.sbatch holdout 1017432
```

接著用 `sbatch --parsable --array=0 bench/distill/job.sbatch metrics 1017432 <新作業編號>` 做統計。若原清單不在，可用 `sbatch --parsable --array=0 bench/distill/job.sbatch frozen plan` 從相同版本的資料與清單重建，替換 1017432。第一輪清單可用環境變數 `FIRST_PLAN` 指定。

## 合成資料的訓練與選擇

從第一輪的固定參數與獨立生成的訓練文章開始。重訓有浮點歸約和硬體差異。原始封裝的檔案與雜湊供直接驗證。

* 1017277 使用 `sbatch --array=0-15 --export=ALL,COUNT=64 bench/distill/job.sbatch train fit`。1017351 使用 `sbatch --array=0-15 --export=ALL,COUNT=128,LEARN_JOB=1017277 bench/distill/job.sbatch train joint`。內部只取合成語料和 Python 標準函式庫。
* 1017369 使用 `sbatch --array=0-15 --export=ALL,TOPIC_SEED=82413761 bench/transfer/job.sbatch prose`。在 1017412 使用 `sbatch --array=0-15 --export=ALL,COUNT=48,FRESH=1,PROSE_JOB=1017369,JOINT_JOB=1017351 bench/distill/job.sbatch proxy <候選名稱清單>`，其中候選名稱見 [choice.json](results/choice.json)。
* 以 `sbatch --array=0 bench/distill/job.sbatch finalize 1017412` 匯出資產至作業目錄。使用新工作編號重現時，需將相依的舊工作編號換成新編號。提交檔已固定採用該次勝出的單一設定。若在上述 proxy 命令只傳入 `standalone`，會執行封裝後的獨立實作。
