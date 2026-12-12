# 誤差與精度配置實驗的作業紀錄

提交主機為 `25a-lgn02`，每次排程前查詢 `sinfo -a`，採 `h200_256gpu` 分區、帳戶 `ACD115198`、作業名稱 `test`。日誌均在 `logs/slurm/slurm-<作業編號>_<分片>.out`，16 片對應 0–15，單片為 0。用 `squeue -j <作業編號>` 查詢，以 `sacct -X -j <作業編號>` 查看已結束作業。每個分片一張 H200。本表所有工作都以完整作業為相依條件，沒有與前一陣列重疊。

| 作業編號 | 分片 | 內容 |
| --- | ---: | --- |
| 1017988 | 16 | 診斷腳本與舊的 variants 模組同名，匯入失敗 |
| 1018005、1018022 | 各 16 | 診斷層索引覆蓋文章索引，未讀到對應的合成問題。相依訓練取消 |
| 1018025 | 16 | 修正後比較恢復原始 K、V 或不同精度位置的影響。只用合成資料 |
| 1018041、1018042 | 各 16 | 自建向量擬合 128、384、512 維預測的殘差碼本，在合成資料上估計不同配置的影響 |
| 1018059、1018076 | 各 16 | 固定 256 維預測，訓練較小的碼本，對照六種 K、V 成本配置 |
| 1018107、1018108 | 各 16 | 384 維版本以自建文章與標準函式庫訓練按誤差分配精度及校正的參數，再用合成文章檢驗 |
| 1018127、1018128 | 各 16 | 256 維、K6 V4 版本的精度參數訓練與測試，包含重複詞分組及倍率對照 |
| 1018164 | 16 | 診斷能否從已測位置的誤差推估未測位置 |
| 1018168 | 16 | 以種子 4718379 產生新合成材料 |
| 1018187、1018189 | 各 16 | 固定較寬的共享表示，縮小每個位置的殘差碼本，比較五種組合 |
| 1018224 | 16 | 使用 4-bit 額外投影，檢查還原誤差 |
| 1018255 | 1 | 量測各候選獨立固定資產的實際 torch.save 位元組 |
| 1018278、1018298 | 16、1 | 80 篇獨立合成文章選型及獲選版本的兩檔封裝 |
| 1018299 | 1 | 封存程式與固定資產、三種長度邊界測試 |
| 1018300、1018301 | 16、1 | 用封裝重新計算合成面板、核對數值 |
| 1018303 | 1 | 建立排除歷史題目的延後提問清單 |
| 1018305、1018306 | 16、1 | LongBench v1 配對生成與統計 |

## 本地重現

在專案根目錄使用既有的 `KV_WORK`（預設為 `/work/$USER/edgeai-kv`）和本地模型、LongBench v1 資料、相同版本的 Python 環境。先確認分區、使用中的作業和空餘配額。下列指令使用已封存的兩個提交檔和清單 1018303，統計時會更新本機的 results/holdout.json。

```bash
set -e
hostname
sinfo -a
squeue -u "$USER"
verify_id=$(sbatch --parsable --array=0 bench/spectral/job.sbatch verify)
echo "$verify_id"
hostname
sinfo -a
eval_id=$(sbatch --parsable --dependency=afterok:"$verify_id" --array=0-15 bench/spectral/job.sbatch holdout 1018303)
echo "$eval_id"
hostname
sinfo -a
sbatch --parsable --dependency=afterok:"$eval_id" --array=0 bench/spectral/job.sbatch metrics 1018303 "$eval_id"
```

若需要重建清單，請使用[最初的五份清單](../transfer/jobs.md)及作業 1017138、1017432、1017940 的 plan.json。固定檔案後用單片作業 `bench/spectral/job.sbatch frozen plan` 重建，將上述 1018303 替換為新編號。可用 `python3 bench/spectral/audit.py 1018303` 只核對清單中繼資料。選型與獨立封裝重現的共用環境變數為 `COUNT=80,PROSE_JOB=1018168,CAL_SEED=67310389,PANEL=1`。在 16 片陣列上使用 `bench/spectral/job.sbatch compare standalone` 可以重現獲選版。研究模式另設 `VARIANT=compact6x4,LEARN_JOB=1018127`，將 standalone 換成 `latent joint0 joint1 vote0.5 narrow1 dim384x6x4`。候選的校準與訓練產物保存在工作儲存區，實際提交目錄不依賴這些檔案。

排程稽核程式 [quota.py](quota.py) 從四輪 jobs.md 提取作業編號，只核對 Slurm 回報已結束且有配置 GPU 的時段。第三輪作業 1017637 和 1017638 的重疊情況見[紀錄](../latent/jobs.md)。
