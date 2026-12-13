# Slurm 作業與重現方法

## 這次的執行紀錄

2026-12-13 於 `25a-lgn02` 以 `sinfo -a` 核對隱藏分區 `h200_256gpu`。作業名均為 `test`，帳號 `ACD115198`。每個陣列元素 1 張 H200，8 CPU，96 GiB 主機記憶體，4 小時上限。[作業腳本](pool.sbatch)與[常駐程序](host.py)按分片讀取工作。下表時間為臺北時間。

| Slurm Job ID | 用途 | 日誌 |
| --- | --- | --- |
| 1030021 | 17:48 起首批 16 張。啟動時兩個分片需補上 | `logs/slurm/slurm-1030021_<0..15>.out` |
| 1030040 | 17:50 起只補原本的 2、14 | `logs/slurm/slurm-1030040_2.out` 和 `logs/slurm/slurm-1030040_14.out` |
| 1031562 | 21:27 送出，依賴 `afterany:1030021:1030040`。在兩個舊作業全部結束後於 21:50:05 接手，22:47:57 至 22:47:58 完成，16 個元素的 `sacct` 皆為 `COMPLETED`、退出碼 0:0 | `logs/slurm/slurm-1031562_<0..15>.out` |

[分片紀錄](results/ledger.json)中的 `slurm_job` 是該元素自身的 Job ID，未必等於表中的陣列 ID。每行含實際跑的 GPU 編號、分片索引、開始時間與耗秒。目錄 `/work/asciibase64/edgeai-kv/astra-v1/results/<tag>` 保留同名的原始結果。Git 工作區僅封存任務規格、摘要與稽核雜湊，無須分發題目或回答。開發期間曾有學習試跑與產生器失敗，清單見 `failed_tasks_remaining`。自動重試前保留舊工作描述，另列 `retried`。例如 `guard11` 和 `classic8` 首輪的區域函式遮蔽問題於 21:18 修復，修復時跨越兩程序的分片被雜湊核對攔下，全部從編碼重跑。

## 重現前提

* 由本專案根目錄執行。沿用 `$KV_WORK/env/bin/python`、`$KV_WORK/model` 的離線 Qwen3-8B，以及 `$KV_WORK/LongBench/LongBench` 的評分實作。啟動時設定的 Python 搜尋路徑見 [pool.sbatch](pool.sbatch)。壓縮器本身只用競賽允許的匯入。
* 代理清單、問題和獨立參考檔案位於 `$KV_WORK/oj-proxy-v1/{dev,replication,blind,dx-lb}`。見[代理資料說明](../oj_proxy/README.md)和[英文清單](../v13/results/lb-plan.json)。QuALITY 及 RULER 用 [fresh174 清單](../fresh174/results/plan.json)及 `$KV_WORK/fresh174/1021419`。遷移檢驗另需原始 RULER、QuALITY、`$KV_WORK/data`、RACE-high 與 `$KV_WORK/fusion200/quality-train.parquet`，逐一核對見 [external.py](external.py)。這支程式的雜湊也包含在輸入清單中。
* [舊 640 題](legacy.py)依賴原本的 `$KV_WORK/fixed/1019603`、`$KV_WORK/rate174/1025857`、`highrate/submissions/blend` 和 `bench/blend/freeze.json`。測試前驗證 [sentry192 雜湊清單](../sentry192/results/1025858-shards.json)，舊分數不充當本次 BF16 分母。
* 指定的壓縮器只需 [blind-lock.json](blind-lock.json) 內的兩檔組合。另以 [recipes.json](recipes.json) 與 [rebuild.py](rebuild.py) 從 `v13_exact` 重建程式碼、比對其 SHA-256。資產直接核對已凍結的位元組。重新訓練固定參數可能因浮點順序產生不同的雜湊。訓練與合併規格見 [dyn1](results/dyn1/run.json)、[dynmake](results/dynmake/run.json)、[bid2](results/bid2/run.json)、[bid2make](results/bid2make/run.json)。

## 用相同程式重跑

以下指令在已設好相同離線資料的叢集執行。先從 `squeue` 確認本專案沒有其他 GPU 配置。以新的專用目錄重跑，舊的 `astra-v1` 僅用來查證紀錄。先做不載入模型的檔案核對，再用一次陣列配置跑完整驗收。重新執行已揭曉的 blind 屬於回歸測試。

```bash
export KV_WORK=/work/$USER/edgeai-kv
export ASTRA_POOL=astra-check-$(date +%s)
PY=$KV_WORK/env/bin/python
hostname
sinfo -a
squeue --all --user="$USER"
"$PY" -B bench/astra/check_delivery.py
mkdir -p logs/slurm
sbatch --export=ALL,ASTRA_POOL="$ASTRA_POOL" --array=0-15 bench/astra/pool.sbatch
```

記下 sbatch 回傳的編號，以 `squeue --all -j <編號>` 確認 16 個分片均已啟動。日誌位於 `logs/slurm/slurm-<編號>_<分片>.out`。以下控制程式只驗檔、排程與監視，不在登入節點載入模型或執行推論。

```bash
"$PY" -B bench/astra/replay.py --show check pair external blind replication prompt legacy panels handoff repseed overview compatibility supplement batch30
"$PY" -B -u bench/astra/replay.py check pair external blind replication prompt legacy panels handoff repseed overview compatibility supplement batch30
```

`batch30` 額外用同一組兩檔跑 [30 題合成計時](batch30.py)，延後和完整提問各自獨立，總共八個分片。每片用兩個新的程序，模型與 tokenizer 都傳給兩次建構子。`supplement` 追加 [Keel 的 40 個合成壓測](keel_margin.py)和[容量分析](anchor.py)，不重用任何盲測題做選版。`pair` 將選出的版本一起跑，使用新標籤 `verifylb` 及 `verifyreg`。首次實驗的 `accept` 由相同題號與版本雜湊的 `classic6–8` 和 `guard9–11` 合併。主驗收統一輸出到 `results/accept`。壓測在重跑時使用 `verifytime`，本次將同一規格的 `timing3`、`timing4` 交叉核對。其餘分片按 [replay.py](replay.py) 的相依性彙整。若只是監看終端斷線，可以用相同參數加 `--resume`，會檢查完整工作描述、分片編號與各推論分片記錄的候選程式及資產 SHA-256。此選項不會重新提交錯誤的分片。若改過檔案、清單或設定，應開新的目錄。

```bash
D=$KV_WORK/$ASTRA_POOL
ls "$D"/{active,queued,fail}
# 確認驗收已完成、沒有執行中或待派送的項目後才結束本次配置
touch "$D/STOP"
```

## 補充稽核

`1030021` 啟動期間的開發中間版本已搬到 `/work/asciibase64/edgeai-kv/astra-v1/variants/`，共 103 組。搬移前後的 `variants.sha256` 逐檔核對成功。[重建紀錄](results/checkstandalone/summary.json)於搬移後產生，仍能從原始來源產生相同的候選程式，無需把開發版本放回提交目錄。

原本已完成的 `classic8` 使用相同英文題號，省去重複的 BF16 推論。`paired_answers.py` 在工作節點釋放本機暫存前核對模型輸出和原分片，合併比對全文原始字串，產出 [textreport](results/textreport/summary.json)。重跑時 `pair` 直接使用相同一批的 BF16，不需這個補充步驟。

階段切換時 `sinfo` 曾回報 `slurm_load_partitions: Socket timed out on send/recv operation`。已在同一主機核對 `/etc/slurm/slurm.conf` 的分區和既有 sbatch 陣列。兩個中斷的彙總任務已接續完成，原始分片沒有重跑。控制程式會先核對該機的 Slurm 分區設定，檔案不適用才查詢 `sinfo`。每支 worker 另核對 `SLURM_JOB_PARTITION`。

完整提示的額外首步診斷由 [handoff.py](handoff.py) 呼叫 [alternate.py](alternate.py)，保留各題原來的生成上限。以相同封包比較裁切重播、沿用 prefill 預測、保留原列並重播三個流程。只跑 v13、選版勝出者和保守對照。英文 LongBench 分 32 片，代理複驗分 48 片，沒有盲測入口。專案工作池使用 [handoff_schedule.py](handoff_schedule.py) 按既有實測耗時重新分配尚未執行的分片，在 640 題長答分片陸續釋放資源時，改由 [share_queue.py](share_queue.py) 讓先空出的常駐 GPU 優先領取預估耗時較長的分片。全部題號與分片索引保持不變。這些是額外的單程序敏感度檢查，彙總見 [compatibility](results/compatibility/report.md)。

最終封存為 `astra-v1/results/archive3`。包含 65 組工作、368 份原始分片的 SHA-256，以及 153 個隨附檔案，另有 [索引](results/index.json) 和 [分片紀錄](results/ledger.json)。節點完成 521 項檔案比對，本地再核對 153 個隨附檔案、127 份程式與規則來源。分片紀錄包含整段研究的 281 種已完成工作標籤，排除產生這份紀錄的最後封存工作本身。

首次驗收使用 [evidence.py](evidence.py) 收集可分發的報告，以原始分片雜湊提供稽核依據。[verify_archive.py](verify_archive.py) 能離線驗證提交檔、程序來源、選版順序、各組實際分片數量及附帶的報告。工作池封存時另用共享磁碟上的原分片做逐檔 SHA-256 比對。原始分片未放進程式庫。在本機從專案根目錄執行 `python3 -B bench/astra/verify_archive.py` 時，`raw_checked` 為 false，代表只驗證可取得的封存檔案。


## 補充驗證的範圍

* [三種首步流程](results/compatibility/report.md)在英文與短答兩組沿用每一題的生成長度上限。診斷版以 `BytesIO` 做記憶體內序列化，收集 token 並檢查解碼後文字。其秒數涵蓋額外檢查，請用獨立程序的 [同題總表](results/overview/report.md) 比較效能。
* [容量假設](results/anchor/report.md)只取封包成本。原始分片的 SHA-256 和每題兩種時機的 byte 數一併記錄。在同一套資料中抽 30 個不同題號，隨機選其中 k 個完整提問，k 從 0 到 30 每 3 題一格。離線驗證還會用原生大整數檢查條件上界，包含每一題只選一個時機的限制。
* [30 題計時](results/batch30/summary.json)以同一種合成帳目產生六種問題，長度為 4,096、6,145、8,193、12,288、16,384 tokens，生成上限依序涵蓋 16、32、128 和 512 步。壓縮時先處理全部前綴，再於另一程序處理完整批次。還原期間另以外部檢查阻止任何模型子模組的前向運算。單題時間為兩階段的六項耗時總和，整批時間另計 Python 啟動與結束、載入、初始化、合成資料分詞、檔案和檢查。延後問題用因果分塊，完整提示採裁切重播，各自測量速度，未使用答案或計算題目分數。
