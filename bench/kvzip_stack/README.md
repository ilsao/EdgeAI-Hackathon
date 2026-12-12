# KVzip 選位與五件組實驗

[完整測量結果](results/REPORT.md) · [凍結設定與上傳檔雜湊](results/frozen.json) · [新留出集文章清單](results/fresh-ids.json) · [Slurm 階段與重跑記錄](results/jobs.json) · [逐批執行 Job ID](results/executions.json)

## 實驗配置

| 名稱 | 選位 | RazorAttention | 頁表示 | 係數精度 | 封裝 |
|---|---|---|---|---|---|
| G0 | CompressKV，90% | 選位後合併普通 head 的中段 | guarded PuzzleKV | MixKVQ | 直接重用原有 DEFLATE、單流及分欄 Zstd |
| G1 | KVzip-style replay，90% | 同 G0 | 同 G0 | 同 G0 | 分欄 DEFLATE、單流及分欄 Zstd |
| G2-50 / 30 / 20 | KVzip-style replay，按原始全層 head-token 數配置 50% / 30% / 20% 儲存位置 | 先在原文章定義中段，再選其餘位置 | 同 G0 | 同 G0 | 同 G1 |
| G3-old | CompressKV，同凍結 G2 的預算 | 同凍結 G2 | 同 G0 | 同 G0 | 分欄 DEFLATE |
| G3-no-Razor | 同凍結 G2 | 所有 head 在原文選位，移除中段補償 | 同 G0 | 同 G0 | 分欄 DEFLATE |
| G3-dense | 同凍結 G2 | 同凍結 G2 | 直接編碼每頁 K/V | 同通道分配 | 分欄 DEFLATE |
| G3-int4 | 同凍結 G2 | 同凍結 G2 | 同 G0 | 右因子統一 4-bit | 分欄 DEFLATE |

保留率是儲存 head-token 預算。G1 的 90% 發生在 Razor 合併之前。G2 每個普通 head 的中段最多占一個儲存位置，還原時按原數量重複同一組 K/V。這使同一 logit 的注意力質量乘以重複數。當原中段各個 logit 或 value 相異時，均值仍產生近似誤差。檢索 head 能從整篇文章選位，首 4 與尾 8 個位置受到保護。跨層按 D 權重重新分配未飽和的預算。每個 head 上限是可選位置數，實際全域保留率列於報告。對每個 head 都會交付有效長度，layer 內長度不等時逐 head 提供可見 mask。

KVzip 的實作使用固定重建指令，每回合 teacher-force 1,024 個原文 tokens 並提供前 8 個 tokens 為線索。前向運算可見整篇文章的預填 KV，每個 head 的分數取對應區塊加上 sink 與當前 replay 的局部 softmax 峰值。這是本專案的分塊適配，原論文及參考實作見[方法說明](../highrate/RESEARCH.md)。32-token 頁保留精確首尾頁，內頁的 K/V 局部 rank 為 16/14，左因子用 4-bit。以完整還原後的頁誤差決定是否使用重擬合的右因子。K 通道依文章尾端 queries 的平均絕對值與通道範圍排序，前 6 通道保留 BF16、接下來 38 通道用 4-bit、其餘 84 通道用 2-bit；V 用 2-bit。開發集三種封裝只讀取同一份量化欄位。另在凍結候選的四個留出集及 16k 壓測，同時測單流 DEFLATE，和分欄 DEFLATE 配對，以比較兩種可直接提交的封裝。這裡取用 CacheGen 的熵編碼思路，分欄 Zstd 或 DEFLATE 依 K/V、欄位型別、byte offset 分流。[KVzip 原論文](https://arxiv.org/abs/2505.23416) · [RazorAttention 原論文](https://arxiv.org/abs/2407.15891) · [CacheGen 原論文](https://arxiv.org/abs/2310.07240)

## 為何中段補償和 KVzip 選位可能互相影響

對未知 query $q$，令被合併的 $m$ 個位置的 logits 為 $z_i=q^T k_i/\sqrt d$。原中段的注意力質量為 $Z=\sum_i e^{z_i}$，對輸出的分子貢獻為 $N=\sum_i e^{z_i}v_i$。重複 $m$ 次均值 K/V 後，這兩個量變成 $m e^{\bar z}$ 與 $m e^{\bar z}\bar v$。重複數保留了 token 數量；依 Jensen 不等式，質量 $m e^{\bar z}\le Z$，同一中段的 logits 全相等時等號成立。若被合併的位置包含對某個未來 query 很重要的 token，對應的權重和 V 內容可能同時改變。

因此同一批原始位置要先決定是以獨立 KV 儲存、以均值表示，還是完全移除。G2 按這三種角色分配預算，每一個均值只占一個儲存位置。在確定實際保留位置後才做頁面分解和量化，最後才測量序列化 bytes。開發結果分開列出自由 top-k 落進原始中段的比率、被還原為可見的比例，以及量化後的 attention output 誤差，可檢查控制不同誤差來源的效果。

## 測試切分與決策

使用原版 LongBench-v1 題目模板，切在文章結束處。生產程序只讀取前綴 ID，編碼分片內所有文章並將 torch.save payload 寫入磁碟後退出。另一程序從磁碟解封，codec 使用空的模型與 tokenizer 參照即可還原。此時才以原始 position IDs 輸入後綴，greedy 生成沿用各任務原本的輸出上限。新鮮資料重新評 BF16。原開發集、留出 A/B/C 按逐題 ID、原始 bytes 與 prefix 長度核對後重用已評的 BF16 分母。各組皆採原版任務 metric，排行平台隱藏題與評分可能不同。

固定 D 資產由 96 篇英文與 96 篇中文獨立合成文章校準出選位 heads 與 layer weights。Razor retrieval mask 來自另一個固定的重複隨機 token 探針。[校準結果](../scale-results.md) · [選位資產來源](../razor_factor_export.py) · [retrieval 探針](../razor_probe.py)

G2 只依完整 dev 100 題的 portable 封裝選擇，依序取符合 Performance ≥98 或 ≥95 且單題最長 <60 秒的最高實測壓縮率，皆未達時取最高 Performance 並標示探索結果。G1、G3、留出資料皆不參與 G2 的決策。G1 是唯一開發分數達標的順序版，在留出作業開始前以 freeze_g1.py 另行凍結，與 G2 逐題配對驗證。A/B/C 曾用於先前的研究。新的 fresh 100 題在本次開發結果出爐前凍結，以固定 seed 3280407 取 20 個任務各五題；排除 dev/A/B/C 的題號與標準化文章 SHA-256，前綴與完整 prompt 長度都在 4k–16k。每項設定均跑完整對應題組。4608-token smoke 與 16384-token 壓測只驗證直接介面、封裝、時間與空間。

## 封裝與重現

G2 候選集中在 [frozen](../../highrate/kvzip_stack/frozen)，G1 候選在 [frozen_g1](../../highrate/kvzip_stack/frozen_g1)。每個目錄有一對 compress.py 與 assets.pt。portable 是分欄 DEFLATE，portable_single_deflate 是單流 DEFLATE。這兩種上傳封裝只依賴官方套件清單及 Python 3.13 標準函式庫的 zlib。兩個 research 目錄使用 ctypes 載入系統 libzstd.so.1，僅供研究。assets.pt 只有靜態參數與設定，同一文件的長度、補償次數、形狀、量化資料等均保存在 payload。逐欄雜湊、還原 BF16、可見性 mask 與生成答案會在每一題逐一核對。角落情況的 public compress/decompress 直接呼叫由 smoke / 16k 壓測覆蓋。主實驗共用同一份選位及數值編碼後的欄位，各路獨立封裝、實際存讀與完整解碼，計時均加回共用前綴與數值編碼費用；研究檢查、額外載模和計分在單題計時之外。

使用專案模型和環境。從專案根目錄用 sinfo -a 確認分區，再依下列順序執行。同時最多 16 張 H200。

1. 依 [bench 環境說明](../README.md) 準備模型、LongBench-v1、既有 BF16 參考分片與 D 資產。設定 KV_WORK（預設 /work/$USER/edgeai-kv）。用專案 Python 執行 `bench/kvzip_stack/build.py g2_30` 產生四個開發版及 smoke 用消融，初始 30% 僅用於 smoke。
2. `sbatch bench/job.sbatch kvstack-split` 凍結 fresh 資料，再送 `sbatch bench/job.sbatch kvstack-smoke smoke`。
3. `sbatch --array=0-15%16 bench/job.sbatch kvstack-eval dev`，完成後用 `sbatch bench/job.sbatch kvstack-freeze DEV_JOB_ID` 凍結。此步一併組建該保留率的四個消融。用專案 Python 執行 `bench/kvzip_stack/freeze_g1.py DEV_JOB_ID` 鎖定另一組通過開發門檻的順序版。
4. 依序送 `sbatch --array=0-15%16 bench/job.sbatch kvstack-eval STAGE`，STAGE 依次為 ablation、fresh、A、B、C。可使用 Slurm aftercorr 讓同一 shard 的下一階段接續啟動；每條鏈同時僅占一張 GPU。
5. `sbatch bench/job.sbatch kvstack-stress stress` 量測四種封裝的 16k 直接介面，然後 `sbatch bench/job.sbatch kvstack-distortion` 計算四篇獨立文章上的重建、注意力失真。每次實際提交都要把回傳 ID 更新至 results/jobs.json，日誌位於 logs/slurm/slurm-JOB_SHARD.out，非 array 作業的 SHARD 由 Slurm 填入。
6. 使用含 NumPy、Matplotlib 的 Python 執行 `bench/kvzip_stack/report.py`。它會核對所有輸出分片、分母、樣本互斥、封裝總 bytes 和兩個上傳檔的 SHA-256，再產生 Markdown、CSV、JSON 與 PDF。原始輸出位於 $KV_WORK/kvzip_stack/JOB/SHARD.json。results/samples.csv 收錄所有量化路徑與封裝的答案，保留個別任務分數方便重算。

G0 的歷史工作為 1012319 及 1012605。第一次 smoke（1013736）在載入模型時遇到節點顯存競爭，相依作業 1013737、1013739 沒有產生評測資料。本輪改用其他節點後重送，成功的 Job ID 見 [jobs.json](results/jobs.json)。

Slurm 在開發工作中記錄到每個分片約 10–28 GiB 主機 RSS（例 0、10、13）。後續共用節點時配置 96 GiB 主機記憶體及一張 H200。消融第 0 片使用原作業 1013760，第 1–15 片由 1013966 完成並寫入同一組結果；各片保留實際 execution_job，早期第 0 片以 job 欄辨識。替換前仍在等待的工作列在 jobs.json 的 superseded_pending。

第 7–12 個消融分片分配到 006 與 008，checkpoint 載入需要約 40–43 秒，且首題編碼明顯較慢。在這些分片產生答案前，另以 1014039 保留相同設定於其他 H200 複測。本輪留出另行排除這兩節點和先前顯存已被占用的 149。最終結果使用 1014039 的六片，原節點的工作持續到完成或原設定的排程時限。

複測第 9 片在 124 節點遇到另一程序占用約 120 GiB 顯存，成功的補片為 1014088。最終留出評估用 `python bench/kvzip_stack/dispatch.py` 在已確認的 Slurm 登入主機續跑。它根據分片輸出及活動作業補齊四批資料，保留成功分片，累計待跑與執行中的 H200 數量後再發送 sbatch。results/executions.json 記錄實際執行的作業；jobs.json 的 stage_directory_ids 是四批資料的結果目錄名稱。報告以逐題 execution_job 核對來源。
