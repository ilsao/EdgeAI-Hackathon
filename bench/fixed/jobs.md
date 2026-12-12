# 固定資料切分的作業

本輪在 `25a-lgn02` 查詢 `sinfo -a`，使用 Slurm 分區 `h200_256gpu`、帳戶 `ACD115198`、作業名稱 `test`。每個分片一張 H200，16 分片即索引 0–15，單片即 0。完整陣列以 `--dependency=afterok:<前序作業編號>` 串接，惟失敗且已確認結束後重試可用 afterany。每筆日誌都在 `logs/slurm/slurm-<作業編號>_<分片>.out`，可用 `squeue -j <作業編號>` 或 `sacct -X -j <作業編號>` 追查。之前有一次[配置重疊](../latent/jobs.md)，後續完全串接。

| 作業編號 | 分片 | 工作內容 |
| --- | ---: | --- |
| 1019130 | 1 | 固定切分前已提交的擴充文本片段重疊稽核。只計數，沒有進行模型評測 |
| 1019139 | 1 | 固定兩份舊清單，新增前綴、後綴 token 雜湊，檢查沒有同一文章 |
| 1019141、1019166 | 16、1 | 固定的 240 題 dev 上跑原始 blend，計算整體得分與分層區間 |
| 1019194 | 16 | 僅使用既有 128 份自建長文及程式訓練解壓端補償。令 `COUNT=128,DOC_JOB=1018436,TEST_SEED=800150,PROSE_JOB=1017007` |
| 1019217、1019223 | 16、1 | 固定 dev 比較相鄰校正與自適應校正，保留批次數值對照 |
| 1019314、1019349 | 16、1 | 三個版本在 dev 逐題重算並檢查控制組和原始分數的一致性 |
| 1019352 | 1 | 只按 dev 選定一個候選，打包 refined |
| 1019362 | 1 | 封存雜湊並用獨立編碼、解碼程序做邊界檢查 |
| 1019367、1019368 | 16、1 | 固定 validation，逐題驗證與配對重抽統計 |
| 1019409、1019413 | 16、1 | 用相同的已封存程式獨立重跑 dev，和選型工具按題比對基準分數、候選分數及封包大小 |
| 1019466 | 16 | 用相同訓練材料蒸餾逐通道校正，每個分片各自訓練 |
| 1019467、1019475 | 16、1 | dev 上比較相同回答路徑的機率分布，只統計整體結果 |
| 1019546 | 1 | 以 dev 混合 KL 最低的設定獨立封裝逐通道校正 |
| 1019547 | 1 | 封存兩個檔案，跨程序檢查 4,096、8,193、16,384 token 三種長度 |
| 1019548 | 16 | 固定 dev 上 240 題的完整逐題評測 |
| 1019553 | 1 | 核對檔案雜湊和 dev 整體指標，判定是否進行 validation |
| 1019603 | 16 | 逐通道校正版在固定 640 題上的跨程序逐題驗證 |
| 1019613 | 1 | 驗證文章雜湊、封包大小和整體 Performance 的配對差值 |
| 1019688 | 16 | 從 128 份既有自建材料採集每份 512 個殘差向量與前後位置特徵 |
| 1019695 | 1 | 在採集的 65,536 個位置做秩 96 的正則化迴歸 |
| 1019696 | 16 | 在原有 dev 的完整生成路徑比較補償倍率 |
| 1019697 | 1 | 比較低秩修正對混合 KL 及總變差距離的影響 |
| 1019749 | 16 | 用同一批合成材料和標準函式庫程式碼，學習 K、V 間的通道補償 |
| 1019767 | 1 | 平均各分片的校正矩陣並以 SVD 截斷至秩 24 |
| 1019768 | 16 | 比較通道聯合校正在固定 dev 對模型輸出分布的影響 |
| 1019769 | 1 | 計算固定 dev 的混合 KL 和總變差距離 |
| 1019854 | 1 | 從既有 880 筆紀錄核對成績、兩檔雜湊與兩份清單的文章片段重疊。沒有做推論、選型或改動測試題 |

## 重現方式

在專案根目錄使用既有的 `$KV_WORK`、Qwen3-8B、LongBench v1 原始資料及離線 Python 環境。先核對分區和空餘額度，再以 `sbatch --parsable` 搭配 `--array=0` 或 `--array=0-15` 和下表參數執行。每次送出前查詢 `hostname`、`sinfo -a`，使用 `--dependency=afterok:<上一項作業編號>` 串接。模型前推與評測都在計算節點執行。重跑時，統計作業使用相應的新編號，開發比較的固定對照為 1019141，固定校正參數由 1019194 產生。

| 作業 | 腳本及參數 |
| --- | --- |
| 1019139 | `bench/fixed/job.sbatch splits freeze`，若已有清單只比對雜湊和內容 |
| 1019141 | `bench/fixed/job.sbatch run dev` |
| 1019166 | `bench/fixed/job.sbatch summary dev 1019141 blend` |
| 1019194 | `--export=ALL,COUNT=128,DOC_JOB=1018436,TEST_SEED=800150,PROSE_JOB=1017007 bench/fixed/job.sbatch learn_adapter prepare` |
| 1019217 | `bench/fixed/job.sbatch compare dev p1 p1.7 a0.6 a1 a1.6` |
| 1019223 | `bench/fixed/job.sbatch screen 1019217` |
| 1019314 | `--export=ALL,SINGLE=1 bench/fixed/job.sbatch compare dev p1 p1.7 a1.6` |
| 1019349 | `bench/fixed/job.sbatch screen 1019314` |
| 1019352 | `bench/fixed/job.sbatch choose` |
| 1019362 | `--export=ALL,RUFF_BIN=$(command -v ruff) bench/fixed/job.sbatch verify` |
| 1019367 | `bench/fixed/job.sbatch run validation refined` |
| 1019368 | `bench/fixed/job.sbatch report_pair validation 1019367 refined 1019362` |
| 1019409 | `bench/fixed/job.sbatch run dev refined` |
| 1019413 | `bench/fixed/job.sbatch parity dev 1019409 refined` |
| 1019466 | `--export=ALL,COUNT=128,DOC_JOB=1018436,TEST_SEED=800150,PROSE_JOB=1017007 bench/fixed/job.sbatch channels prepare` |
| 1019467 | `bench/fixed/job.sbatch channel_dev 1019466` |
| 1019475 | `bench/fixed/job.sbatch divergence 1019467` |
| 1019546 | `bench/fixed/job.sbatch pack_channels 1019466 1019467` |
| 1019547 | `--export=ALL,RUFF_BIN=$(command -v ruff) bench/fixed/job.sbatch verify channelwise` |
| 1019548 | `bench/fixed/job.sbatch run dev channelwise` |
| 1019553 | `bench/fixed/job.sbatch devgate dev 1019548 channelwise 1019547` |
| 1019603 | `bench/fixed/job.sbatch run validation channelwise` |
| 1019613 | `bench/fixed/job.sbatch report_pair validation 1019603 channelwise 1019547` |
| 1019688 | `--export=ALL,COUNT=128,DOC_JOB=1018436,TEST_SEED=800150,PROSE_JOB=1017007 bench/fixed/job.sbatch contextual prepare` |
| 1019695 | `bench/fixed/job.sbatch contextual 1019688` |
| 1019696 | `bench/fixed/job.sbatch context_dev 1019695 channelwise` |
| 1019697 | `bench/fixed/job.sbatch divergence 1019696` |
| 1019749 | `--export=ALL,COUNT=128,DOC_JOB=1018436,TEST_SEED=800150,PROSE_JOB=1017007 bench/fixed/job.sbatch cross prepare` |
| 1019767 | `bench/fixed/job.sbatch cross 1019749` |
| 1019768 | `bench/fixed/job.sbatch cross_dev 1019767 channelwise` |
| 1019769 | `bench/fixed/job.sbatch divergence 1019768` |
| 1019854 | `bench/fixed/job.sbatch independent` |

[選型](choose.py)和[封裝](package.py)固定引用本次的作業編號。從頭重跑需在獨立副本對應修改編號，保留原本的雜湊與結果。只想複查候選分數時，可直接用現有的封存檔和下方指令，避免再次選型或覆蓋已封存參數。

在原有叢集環境下，[重跑腳本](replay.sh)預設只執行 dev。第二個參數是 `highrate/submissions` 下已有封存 SHA-256 的版本目錄名稱，預設為本次交付的 channelwise。需要保留本地的 `$KV_WORK/fixed/1019141` 以核對 dev 基準，以及 [blend 控制](../blend/results/holdout.json)核對 validation。從專案根目錄擇一執行，先完成開發比較並鎖定版本後才執行 validation。

```bash
bash bench/fixed/replay.sh dev channelwise
bash bench/fixed/replay.sh validation channelwise
```

腳本會檢查分區和本專案的待執行及執行中作業，依序提交測試和統計，保留兩個作業編號於 `logs/slurm/fixed-replay.log`。新結果依編號寫入 `bench/fixed/results/<資料集>-<評測作業編號>.json`。不會重新抽題，也不會覆寫選型、配對比較或封存紀錄。

[Slurm 時間紀錄](results/timing.txt)以 `sacct -n -X -j 1019603 -P -o JobID,State,ElapsedRaw` 取得，第三欄為秒。Slurm 作業配置稽核使用 `python3 bench/spectral/quota.py broad blend fixed`。兩份報告皆為排程系統既有紀錄。作業 1019697 與 1019769 的 dev 診斷均未達事前條件，未執行後續封裝與驗證，收尾只複查已驗證過的 channelwise。
