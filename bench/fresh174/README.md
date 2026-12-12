# 兩個固定版本在新題上的表現

**建議先保留繳交次數。** 在這批 QuALITY 選擇題上，`balanced174` 的兩種壓縮時機都低於 95%，各自的配對重抽 95% 區間上界也低於 95%。若要用這版測 OJ，請只用 [compress.py](../../highrate/submissions/balanced174/compress.py) 和 [assets.pt](../../highrate/submissions/balanced174/assets.pt)。這輪沒有更改提交檔或送出 OJ。

[總表](results/1021433.json) · [逐題分數與封包](results/1021433-audit.json) · [格式錯誤分析](results/1021433-format.json) · [SHA-256 與題目清單](results/plan.json)

## 468 題的配對評測

QuALITY 使用 85 篇文章，每篇抽 4 題，同一批 340 題測兩次。延後提問時同篇的 4 題共用一份壓縮文章，每次都從同一個還原狀態重新開始。完整輸入則把選項、問題和模板一起壓縮，還原後由評測器重播末 token。RULER 的 128 題只測延後提問。合計每個版本有 808 筆評測，用 Qwen3-8B、greedy、關閉 thinking。Performance 為同一列的壓縮後總分除以 BF16 總分，再乘 100。

| 測試 | BF16 得分 | final 得分 | balanced174 得分 | final Performance | balanced174 Performance（95% 區間） |
|---|---:|---:|---:|---:|---:|
| QuALITY 延後提問 | 239/340 | 226/340 | 208/340 | 94.56% | 87.03%（81.56–92.50） |
| QuALITY 完整輸入 | 240/340 | 74/340 | 211/340 | 30.83% | 87.92%（82.49–93.08） |
| RULER 延後提問 | 115.13/128 | 114.03/128 | 112.25/128 | 99.04% | 97.50%（93.91–100.99） |

QuALITY 的絕對答對率，延後提問從 BF16 的 70.29% 降至新版的 61.18%，完整輸入從 70.59% 降至 62.06%。相較舊版，延後提問少答對 18 題，答對率差 −5.29 個百分點（95% 區間 −7.65 到 −2.94）。完整輸入多答對 137 題，差 +40.29 個百分點（+33.82 到 +46.76）。新版完整輸入相對延後提問的 Performance 差為 +0.89 個百分點（−5.53 到 +7.36）。188 題難題子集上，新版延後和完整輸入的 Performance 各為 84.38% 和 88.28%。

RULER 採用逐題部分給分，平均分從 89.95 降至 87.70，滿分題從 98 題降至 92 題。新版 48 題 NIAH 檢索的 Performance 為 98.44%，另外 80 題為 96.82%，其中 32 題問答為 95.83%。抽樣刻意調低檢索題占比，舊 128 題的總分不適合用來估計同一分布下的進步幅度。

## 失分原因與限制

下表是看到總分後的診斷，使用已儲存的格式旗標，未重算或放寬主指標。QuALITY 忽略大小寫和頭尾空白，要求完整輸出只有一個 A、B、C 或 D。若輸出多餘文字，無法從旗標判斷內容是否正確。

| 模式 | BF16 答對且新版也對 | BF16 答對但新版選錯字母 | BF16 答對但新版格式不符 | BF16 失分但新版答對 |
|---|---:|---:|---:|---:|
| 延後提問 | 198 | 26 | 15 | 10 |
| 完整輸入 | 202 | 8 | 30 | 9 |

完整輸入失分以格式不符為主。延後提問有 26 題改選錯誤選項，顯示要同時關注內容保真度與回答格式。這些數字無法確認 OJ 的題型混合比例、字串比對細節或先前 #864 失分的原因。

題目採樣時排除本地 LongBench 與先前兩份 RULER 名單中已知的正規化全文重複，並排除先前 132 個 RULER 列索引。QuALITY 是本次加入的外部測試，RULER 沿用原本題型，換了新樣本。檢查無法排除片段重疊、近似題或基礎模型預訓練時接觸過公開資料。這次測得跨任務落差，可能涉及選型偏差、任務、提示與計分方式的差異，無從只用這輪結果區分成因。後續若依本次結果調整超參數，這批資料應標作已參與開發。沿用固定 dev 做調整，固定 validation 做版本評估，記錄每次使用。

區間為 10,000 次配對重抽的百分位數，QuALITY 按文章整組抽樣，RULER 在每個任務內抽樣。沒有做多重比較校正。這些區間只計入上述抽樣的變動，無法用來估計官方過關機率。

## 封包與耗時

| balanced174 | 封包數 | 總位元組比 | 最低單筆 | 載入及還原平均 / P95 |
|---|---:|---:|---:|---:|
| QuALITY 延後提問 | 85 | 174.91× | 174.85× | 0.363 / 0.556 秒 |
| QuALITY 完整輸入 | 340 | 175.02× | 174.93× | 0.323 / 0.354 秒 |
| RULER 延後提問 | 128 | 175.25× | 174.93× | 0.400 / 0.529 秒 |

總計 553 份封包為 175.07×，全部至少 174×。H200 上的 `torch.load` 加 `decompress` 平均 0.347 秒，P95 為 0.524 秒。單題全流程最長 12.41 秒，包含 prefill、壓縮、序列化、載入、還原和生成。這些時間不代表官方 RTX 5090 的速度。

## 資料與重現

[評測設計](protocol.md)和[輸入清單](results/plan.json)在推論前固定。對照組 `final` 與候選 `balanced174` 的 SHA-256 會在每個階段重新核對。下載的公開資料為 [QuALITY 驗證集](https://huggingface.co/datasets/tasksource/QuALITY) 與 [RULER 預生成測試集](https://huggingface.co/datasets/simonjegou/ruler)。兩者的版本及檔案雜湊記在輸入清單內。[QuALITY 原始標籤說明](https://github.com/nyu-mll/quality)定義選項從 1 開始和難題的判定。RULER 採用[既有切分函式](../ruler/plan.py)，把指令、問題、回答開頭放在還原之後，並去除已解答的教學例。這是本地改編的測試流程。

先在專案的 Slurm 主機確認 `hostname`、`sinfo -a` 和當下專案的在跑卡數，有 16 張可用額度時再跑整個陣列。需要既有的 `$KV_WORK` 環境、Qwen3-8B、LongBench 本地資料、舊 RULER 名單及兩組已鎖定的提交檔。公開資料可用 [RULER 下載腳本](../ruler/download.sh) 和 [QuALITY 下載腳本](download.sh) 準備。模型、暫存與評測結果留在本地。重現本次量測時，若原本的 `$KV_WORK/fresh174/1021419` 仍在，可以直接用原來的固定清單。

```bash
hostname
sinfo -a
squeue -a -u "$USER"
plan=1021419
run=$(sbatch --parsable --array=0-15 bench/fresh174/job.sbatch run "$plan")
echo "$run logs/slurm/slurm-${run}_%a.out"
hostname
sinfo -a
report=$(sbatch --parsable --dependency=afterok:"$run" --array=0 bench/fresh174/job.sbatch report "$plan" "$run")
echo "$report logs/slurm/slurm-${report}_0.out"
```

若要從原始資料重新建清單，在獨立的專案副本執行 `sbatch --array=0 bench/fresh174/job.sbatch freeze`。完成後將上面的 `plan` 改為新編號，核對新舊清單的 `rows` 和資料、提交檔雜湊。此步驟會重建副本的 `results/plan.json`。

[本次作業紀錄](jobs.txt)包含 Job ID 和日誌路徑。第一次建清單的作業 1021413 在匯入模組時因搜尋路徑錯誤退出。修正評測環境後，1021419 建立清單，1021433 的 16 個分片各用一張 H200。每個分片先壓縮全部輸入，再由新程序讀回實際以 `torch.save` 儲存的物件。還原器建立時沒有提供模型或 tokenizer，生成器另行載入模型。最後才啟動計分程序，讀取新資料的正確標籤。逐題報告僅存分數和量測資料，沒有收錄文章、問題、預測文字或正解。 1021462 彙整配對統計，1021478 以 `sbatch --array=0 bench/fresh174/job.sbatch diagnose 1021433` 完成失分診斷。
