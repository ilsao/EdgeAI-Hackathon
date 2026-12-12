# 解壓校正的作業與重現

每次提交前均在 `25a-lgn02` 查詢 `sinfo -a`，使用 `h200_256gpu`、`ACD115198`、作業名稱 `test`，各片一張 H200。作業之間以完整陣列的相依條件串接。以下作業的日誌均在 `logs/slurm/slurm-<作業編號>_<分片>.out`，單片索引為 0，16 片的索引為 0–15。可用 `squeue -j <作業編號>` 查看執行狀態，以 `sacct -X -j <作業編號>` 查看已完成的作業。包含先前超額配置事件的說明在[第三輪日誌](../latent/jobs.md)。

| 作業編號 | 分片 | 內容 |
| --- | ---: | --- |
| 1018744 | 16 | [校正係數訓練](../broad/train_mix.py)，128 份材料。早期階段的來源與數值在 [broad 的紀錄](../broad/jobs.md) |
| 1018766、1018767 | 各 16 | 80 份隨機事實與密集紀錄短答開發組，32 份長文開發組 |
| 1018786 | 16 | 以種子 403670109 另外產生 768 則帶有已知事實的自建短篇 |
| 1018790 | 16 | 以種子 94532276 產生 512 篇六種文體的中英文文章 |
| 1018791 | 1 | 依開發組自動選擇，打包兩種容量 |
| 1018810、1018812 | 各 1 | 驗證及封存兩個容量版本，分程序測試三種長度 |
| 1018813 | 16 | 主候選在 32 份長文開發組上的獨立封裝重現 |
| 1018814 | 16 | 48 份未見文體組，六類延後提問的預測分布 |
| 1018818 | 16 | 80 份獨立隨機事實文章與密集紀錄的 240 題短答 |
| 1018836 | 1 | 核對封裝一致性、邊界長度和獨立合成驗收結果 |
| 1018896、1018912 | 各 1 | 單次建立 640 份 LongBench v1 清單，核對所有 ID 和前四輪文章雜湊，兩版清單相同 |
| 1018938、1018939 | 各 16 | 在完全相同的清單上分別執行兩個預算版本 |
| 1018940、1018956 | 各 1 | 全部推論結束後才計算各版本總分、時間與配對重抽區間 |
| 1018959 | 1 | 配對檢查基準分數、原始大小、清單與兩版整體分數差的區間 |
| 1019072 | 1 | 評測端清點歷史 2,500 個 ID 以外的合格文章，只輸出總數 |
| 1019084 | 1 | 評測端核對原版 21 個任務與本地擴充檔案的 ID 與全文重疊，只統計數量 |

## 重現

使用專案根目錄及原本的 `$KV_WORK`（預設 `/work/$USER/edgeai-kv`）。`bench/blend/job.sbatch` 沿用先前的環境、模型與資料路徑。`STUDY=blend100` 選擇較大的封包，預設為 `blend`。開發比較、獨立封裝重現與合成驗收使用共用的 [compare.py](../broad/compare.py)、[panel.py](../broad/panel.py) 和 [schemes.py](../broad/schemes.py)，中間結果保存於 `$KV_WORK/broad/<作業編號>`。其餘邊界測試和實際清單以 `$KV_WORK/<版本>/<作業編號>` 儲存。

訓練和選型所用環境變數及程式如下表。每次執行先查詢主機及分區，使用 `sbatch` 和上表指定的分片數。16 分片用 `--array=0-15`，單片用 `--array=0`，透過 `--dependency=afterok:<前一作業編號>` 串接。表中的來源編號為此次執行的實際產物，若另行訓練須同步更新來源編號。程式不覆寫已封存的兩檔。已保存的提交程式和固定資產可直接獨立驗證，不需重訓。

| 作業 | 額外環境變數 | 作業腳本與參數 |
| --- | --- | --- |
| 1018744 | `COUNT=128,DOC_JOB=1018436,TEST_SEED=800150,PROSE_JOB=1017007` | `bench/broad/job.sbatch train_mix prepare` |
| 1018766 | `COUNT=80,QUERY_SEED=82097311,PROSE_JOB=1016936,TUNE_JOB=1018744` | `bench/broad/job.sbatch panel latent broad mix1x0 mix0x0.4 mix1x0.4` |
| 1018767 | `COUNT=32,TUNE_JOB=1018744` | `bench/broad/job.sbatch compare mix1x0 mix0x0.4 mix1x0.4` |
| 1018786 | `TOPIC_SEED=403670109` | `bench/transfer/job.sbatch prose` |
| 1018790 | `SEED=94532276` | `bench/broad/job.sbatch outdomain` |
| 1018791 | 預設 | `bench/blend/job.sbatch build` |
| 1018810、1018812 | `STUDY=blend` 或 `STUDY=blend100`，初次格式化提供 `RUFF_BIN` | `bench/blend/job.sbatch verify` |
| 1018813 | `COUNT=32` | `bench/blend/job.sbatch compare blend` |
| 1018814 | `COUNT=48,DOC_JOB=1018790,TEST_SEED=51614786` | `bench/blend/job.sbatch compare latent blend blend100` |
| 1018818 | `COUNT=80,PROSE_JOB=1018786,QUERY_SEED=50675422` | `bench/blend/job.sbatch panel latent blend blend100` |
| 1018836 | 預設 | `bench/blend/job.sbatch checks 1018813 1018814 1018818`

確認專案沒有其他使用 GPU 的工作並查詢 Slurm 即時配額，在專案根目錄執行 `bash bench/blend/replay.sh 1018896`，會以原清單重現兩個版本。腳本會提交作業並依次列出編號和日誌位置。重跑會更新本地結果 JSON，事前保留原紀錄以便比對。若在同一叢集上仍有相關工作，需先等它們結束，或用 `PREVIOUS_JOB` 設定前序作業。腳本不涉及 OJ。

如果工作儲存區原本的清單已不在，使用相同的歷史五個 manifest、四份歷史清單和已封存的雜湊檔。確認分區後，單分片執行 `sbatch --parsable --array=0 bench/blend/job.sbatch frozen plan`，以下游作業 `audit` 核對重建清單。原始 1018896 的 SHA-256 與長度、雜湊交集統計在[分割紀錄](results/split.json)。這次使用 [Slurm 統計](../spectral/quota.py) 核對已記錄的配置時段，執行指令為 `python3 bench/spectral/quota.py broad blend`。曾發生配置超額的時段已保留。

