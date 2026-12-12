# 第三輪作業紀錄

在登入主機 `25a-lgn02` 查詢 `sinfo -a` 後，透過 `sbatch` 送到 `h200_256gpu` 分區。帳號 `ACD115198`，名稱 `test`，每個分片一張 H200。日誌一律在 `logs/slurm/slurm-<Job ID>_<分片>.out`。例如 `logs/slurm/slurm-1017676_0.out`。可執行 `squeue -j 1017676` 與 `sacct -X -j 1017676` 查閱排程。下表中 16 片的索引為 0–15，單片索引為 0。

**排程疏失**　2026-12-12 12:18:20 到 12:18:22（臺灣時間），單片 CPU 合併作業 1017637 沿用 GPU 範本並與 1017638 重疊。Slurm 共配置 17 張 H200，超過規定的 16 張。合併作業只在 CPU 堆疊檔案，沒有用第 17 張 GPU 運算。此後改用 `--dependency=afterok:<前一作業編號>` 串接所有作業，包括合併作業。兩項原始配置及時間可由 `sacct -X -j 1017637,1017638 -o JobID,Start,End,AllocTRES%60` 核對。

| Job ID | 分片數 | 用途 |
| --- | ---: | --- |
| 1017540 | 16 | 僅在自建資料替換原始 K、V，區分刪除與量化誤差 |
| 1017561 | 16 | 128 份自建材料和標準函式庫程式碼的梯度二階矩 |
| 1017583、1017599 | 16、1 | 以 0.20 為正則化下限，分別訓練 K、V 的 Fisher 加權碼本與合併 |
| 1017602 | 16 | 單側與雙側碼本、精度分配的比較 |
| 1017620、1017637 | 16、1 | K、V 聯合投影和量化，合併 |
| 1017638、1017654 | 16、1 | 改為 0.02 正則化下限，訓練、合併 |
| 1017655 | 16 | 聯合投影與較低正則化的比較 |
| 1017676、1017694 | 各 16 | 128 份自建材料上的位置選擇器訓練與獨立合成比較 |
| 1017696 | 16 | 每個保留位置用 17、21、29 或 33 bytes |
| 1017715、1017732、1017734 | 16、1、16 | 正交旋轉最佳化、合併與合成比較 |
| 1017773 | 16 | 將文章摘錄作為獨立查找提示以估計位置重要性 |
| 1017800、1017803 | 1、16 | 以原有的 40,960 個合成向量樣本擬合共享投影，測試直接補回位置 |
| 1017820、1017822 | 16、1 | 固定 256 維投影，擬合並合併殘差碼本 |
| 1017840 | 16 | 實驗分支的量化函數仍綁定到原始碼本，指定寬度與實際寬度不符。整批不列入選型 |
| 1017856 | 16 | 新種子 90123142 生成中英文段落 |
| 1017877 | 16 | 重新綁定量化與還原方法，對照 5 種設定 |
| 1017895 | 16 | 只用自建資料和程式碼學習兩種精度的 K、V 縮放參數 |
| 1017913、1017930 | 16、1 | 80 篇新材料選型，匯出通用參數 |
| 1017932 | 1 | 封存雜湊、跨程序邊界長度與模型檢查 |
| 1017936、1017938 | 16、1 | 用獨立兩檔封裝重現選型結果，核對差異 |
| 1017940 | 1 | 排除已接觸的 ID 與全文雜湊，依約定抽取 LongBench v1 評測清單 |
| 1017942、1017943 | 16、1 | 固定版本跑 LongBench v1，計算分數及分層區間 |

## 重現方式

在專案根目錄執行，使用專案的 `KV_WORK`（預設為 `/work/$USER/edgeai-kv`）、已下載的 Qwen3-8B、LongBench v1、既有[專案清單](../transfer/jobs.md)及 1017138 和 1017432 的兩份清單。確認 Slurm 與專案的空閒額度。下列指令會在本地重現固定版本的邊界檢查與已選題目，重新統計會覆寫本地結果檔。若找不到 1017940 的清單，可在固定雜湊後以 `bench/latent/job.sbatch frozen plan` 單片重建並替換下列 1017940。所有作業都必須經由 sbatch。

```bash
set -e
hostname
sinfo -a
squeue -u "$USER"
verify_id=$(sbatch --parsable --array=0 bench/latent/job.sbatch verify)
echo "$verify_id"
hostname
sinfo -a
eval_id=$(sbatch --parsable --dependency=afterok:"$verify_id" --array=0-15 bench/latent/job.sbatch holdout 1017940)
echo "$eval_id"
hostname
sinfo -a
sbatch --parsable --dependency=afterok:"$eval_id" --array=0 bench/latent/job.sbatch metrics 1017940 "$eval_id"
```

獨立合成面板重現採用 `--export=ALL,COUNT=80,PROSE_JOB=1017856,CAL_SEED=57006617,PANEL=1`、`--array=0-15` 和 `bench/latent/job.sbatch compare standalone`。每個階段在前一個作業成功結束後才開始。實驗版要另設 `GATE_JOB=1017676,SCALE_JOB=1017895,VARIANT=res12x8x7` 並將 standalone 替換成 `control res12x8x7 res8x8x7 tuned1 tuned2`。所有訓練統計均為離線資料，不須在提交目錄提供。選型後的兩個檔案已封存，`build.py` 可檢查程式碼語法樹，`choose.py` 會拒絕覆寫已封存的資產。
