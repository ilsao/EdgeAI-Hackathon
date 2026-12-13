# jointkv 的量化精度與淘汰取捨

最新主要對照已更新為 [v13_r180](../v13/README.md)。

此輪歷史實驗對照為 [spectrum197](../spectrum197/README.md)，它在既有五組固定測試合計 199.11×，最低一組 Performance 為 96.75%。`jointkv` 的程式與校準參數源自 [sentry192](../sentry192/README.md)。提交檔為同一目錄的 [compress.py](../../highrate/submissions/jointkv/compress.py) 和 [assets.pt](../../highrate/submissions/jointkv/assets.pt)，可用 [SHA-256](jointkv.json) 核對。

## 既有延後提問驗證

[作業 1028870](results/jointkv-delayed.json) 的 853 件封包合計從 194.36× 提高到 **264.56×**。所有位置都可見，節省來自殘差的取捨與量化。三組 Performance 都下降，**QuALITY 低於 95%**。本次 H200 最慢一題 32.82 秒，沒有超時。若直接將三組原始得分相加，jointkv 為 680.2143 / 716.2385 = 94.97%，spectrum197 為 97.29%。這批數字只衡量延後提問。

| 測資 | 題數 | spectrum197 壓縮率 / Performance | jointkv 壓縮率 / Performance | jointkv Performance 95% 信賴區間 |
|---|---:|---:|---:|---:|
| LongBench | 640 | 194.32× / 96.75% | 264.62× / 95.38% | 92.65%–98.09% |
| QuALITY | 340 | 192.63× / 97.07% | 259.51× / 93.72% | 88.41%–99.13% |
| RULER | 128 | 195.28× / 99.42% | 266.51× / 96.27% | 91.58%–101.08% |

## 每個 KV head 如何分配空間

壓縮器由最後一個 query 對首尾位置的注意力與集中程度，推估問題是否已經給出。這個判斷可能出錯。壓縮時以原模型的 greedy 續寫作為探測，還原時只用封包與固定參數。

* **完整提問**且原模型在 16 步內結束時，[稀疏方案](joint.inc)對候選位置分別估算淘汰及 2、4、8 位元量化後的注意力輸出誤差，包括 softmax 分母的變化。每列含 K、V 和尺度，四種成本依序為 0、80、144、272 bytes。各 head 以二分搜尋調整每 byte 的代價，讓增加一列和提高精度共用預算。估計只考慮單列變化，多列同時改動可能互相影響。
* [最終設定](adaptive.py)給每個 head 的候選列預算為 `144 × min(48, 5 + 續寫步數)` bytes。[摘要列](merge.inc)以 INT4 Key 近似遺失的注意力質量，再擬合 INT8 Value，另保留末 token 的 INT8 KV。這些欄位全計入序列化大小。只有整件達到 300× 且用量化後封包重播時每步首選 token 都與原模型相同，才接受稀疏結果。還原以遮罩隱藏補齊位置，張量仍為原長。
* **延後提問、長答或稀疏檢查失敗**時，保留每個位置的跨層共享碼及首尾細節。[分配程式](unknown.py)以重播重要度排序，在高關注候選上試算乘積量化（PQ）和 INT4 的誤差。只用共享預測、補 PQ 或改用 INT4 的額外估算成本為 0、15、148 bytes。按單位成本的改善量選擇，必要時直接升至 INT4。淘汰的是個別 head 的殘差。延後與完整提問各用原可變預算的 60% 和 48%，最後依實際 `torch.save` 大小檢查。

## LongBench 開發消融

[篩選程式](screen.py)從既有開發集以種子 20261213 抽 64 題。Performance 為同一提問模式下壓縮總分除以 BF16 總分的百分比。壓縮率用原始 KV 總 bytes 除以封包總 bytes。

| 模式與作業 | 設定 | 壓縮率 | Performance |
|---|---|---:|---:|
| 完整 [1028763](results/dev-1028763.json) | 只允許淘汰或 INT2 | 1182.65× | 6.87% |
| 同上 | 只允許淘汰或 INT4 | 934.35× | 45.44% |
| 同上 | 只允許淘汰或 INT8 | 952.21× | 49.66% |
| 同上 | 淘汰或混合 2、4、8 位元 | 946.74× | 56.00% |
| 完整 [1028837](results/dev-1028837.json) | 混合精度、摘要列、重播檢查及回退 | 445.81× | 100.74% |
| 延後 [1028788](results/dev-1028788.json) | 可變預算 80% | 216.73× | 92.42% |
| 同上 | 70% | 237.99× | 92.30% |
| 同上 | 60% | 263.90× | 96.75% |

前四列共用同一預算上限。第五列同時改變預算與補償方式，無法拆出單一改動的效果。延後提問的 60% 由這批結果選出，樣本小且結果未隨預算單調改變。各列均為開發試驗，不能推算 OJ 分數。1028763 第 0 片遇到其他程序占用顯存，以 1028786 補跑，[彙整](summary.py)作業為 1028836 和 1028886。

## H200 壓力與限制

[1028890 跨程序檢查](results/jointkv-verify.json)通過八例，涵蓋 4,096、8,193 和 16,384 tokens。檢查包含 CPU 封包、以無模型參照的新壓縮器還原、遮罩、有限值、權重版本及 hook 清理。前一次 1028868 遇到同名模組衝突，開發腳本改名為 `screen.py` 後重跑。

16,384-token [表格長答壓測](../timing/profile_kv.py)走共享碼路徑，生成 512 步，壓縮率 314.33×，共 36.88 秒。[計時](verify.py)包含 prefill、壓縮、寫檔、首次還原與生成，未計 `torch.load` 和模型初始化。八例最高 PyTorch 配置量約 28.25 GiB。RTX 5090 的 32 GB 顯存和單題 60 秒限制仍待實測。

## 重現

在專案根目錄使用已備妥的 `KV_WORK`（預設 `/work/$USER/edgeai-kv`）。需有 Qwen3-8B、Python 環境、[LongBench](../fixed/protocol.md)、[RULER 與 QuALITY](../fresh174/README.md) 和 `fresh174/1021419` 清單。[報表](report.py)另會核對 `rate174` 和 `fresh174` 中的 1027631、1026714 原始分片，後者是 spectrum197 的對照。

依 [AGENTS.md](../../AGENTS.md) 在實際執行主機先以 `sinfo -a` 確認分區。以下命令使用 [Slurm 範本](job.sbatch)，每片一張 H200。記錄每次回傳的 Job ID 與日誌路徑 `logs/slurm/slurm-<JobID>_<片號>.out`，使用 `squeue -j JOB_ID` 追蹤。各陣列依序完成後再送下一組，全專案同時最多 16 張。若找不到 `sbatch` 或提交失敗，回報主機和錯誤訊息，勿在登入節點運算。

```bash
mkdir -p logs/slurm
sbatch --wait --array=0 bench/tradeoff/job.sbatch verify jointkv
sbatch --wait --array=0-15 bench/tradeoff/job.sbatch evaluate delayed jointkv
sbatch --wait --array=0-15 bench/tradeoff/job.sbatch evaluate prompt jointkv
sbatch --array=0 bench/tradeoff/job.sbatch report jointkv DELAYED_ID PROMPT_ID
```

最後一行填入兩次評測的陣列 Job ID。只彙整一種模式時，另一個 ID 填 `-`。[四階段評測](evaluate.py)將準備、壓縮、還原生成和評分分開執行，正式計時包含載入封包。延後模式共 1,108 題、853 件封包，完整模式共 980 題、980 件封包。QuALITY 延後模式每篇四題共用一件封包。報表按任務分層、以文章為單位配對重抽 10,000 次，結果寫入 [results](results/)。

要以同組參數重建成品，使用 `python bench/tradeoff/build.py NAME --adaptive --percent 60 --rows 48`，其中 `NAME` 為未占用的目錄名。提交版另以 `ruff format` 0.17.1 排版，建置器的雜湊是排版前的值。實測檔案以 [jointkv.json](jointkv.json) 為準。開發變體則將下表左欄接在 `python bench/tradeoff/build.py` 後，再將右欄接在 `sbatch --array=0-15 bench/tradeoff/job.sbatch` 後。完成後以 `sbatch --array=0 bench/tradeoff/job.sbatch summary JOB_ID` 彙整。

| 建置名稱及選項 | 作業參數 |
|---|---|
| `joint_dev --plain` | `dev prompt 64 joint_dev 0x48 4x48 2x48 8x48` |
| `budget_dev` | `dev delayed 64 budget_dev 80 70 60` |
| `mix_dev --adaptive` | `dev prompt 64 mix_dev 0x48` |
