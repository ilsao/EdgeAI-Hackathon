# 測試與重現

在 `25a-lgn02` 執行。每次提交前用 `hostname`、`sinfo -a` 與 `squeue` 確認主機和佔用，所有模型和評測運算均透過 [job.sbatch](job.sbatch) 執行。每個陣列元素一張 H200，同時至多 16 個。後續計分和其他陣列以 `afterok` 串接，或在先前所有作業結束後提交。完整編號、分片、參數和日誌位置見 [jobs.txt](jobs.txt)，`%a` 是分片編號。

## 檔案

提交資料夾內的兩個檔案可直接使用。[adaptive174.json](adaptive174.json) 記錄 SHA-256。要在本地重跑開發消融，可先用 [build.py](build.py) 和對應的 `.inc` 產生暫時的開發版本。源頭是原版 final，固定資產逐位元相同。格式化使用 Ruff 0.17.7。重建已鎖定的候選無須重新訓練，請在複本上重建以免蓋到本機修改。

```bash
for version in probe174 fit174 search174; do
    python bench/rate174/build.py "$version"
    ruff format "highrate/submissions/$version/compress.py"
done
```

## 執行

沿用 [LongBench 固定資料](../fixed/jobs.md)、[mixed 開發與驗證基準](../mixed/jobs.md)、[嚴格 RULER 128](../ruler/jobs.md) 與同一個 `KV_WORK`。這批既有基準在工作目錄編號 1020792、1020819 和 1019984，完整 delayed 原版則是 1019603。若要在其他環境重現，先準備這些檔案並按對應作業編號修改路徑。完整 640 題第一版 1021049 獨立重跑 BF16，不讀 96 題的分數。第二版 1021224 的 paired 參數會在計分階段載入第一版相同題號與相同模式的 BF16 分數。替代格式同樣沿用 1021028 的匹配基準。

每一列都可依 [jobs.txt](jobs.txt) 的分片數及參數重跑。統計腳本的參數要換成本次 slurm 回傳的陣列 ID，並先確認前置作業成功。以下為完整 LongBench 的執行例。

```bash
hostname
sinfo -a
squeue -a -u "$USER" -o '%i %T %M %o'
run=$(sbatch --parsable --array=0-15 bench/rate174/job.sbatch experiment valfull adaptive174 single delayed,prompt)
echo "$run logs/slurm/slurm-${run}_%a.out"
hostname
sinfo -a
report=$(sbatch --parsable --dependency="afterok:$run" --array=0 bench/rate174/job.sbatch report "$run")
echo "$report logs/slurm/slurm-${report}_0.out"
```

[experiment.py](experiment.py) 依次啟動 prepare、encode、decode、grade，編碼程序結束後再解碼，grade 才使用評分欄位。[ruler.py](ruler.py) 複用原有的嚴格版評測器，替換載入的壓縮器，核對前綴與後綴雜湊。每一輪只寫入統計、封包大小和時間，暫存回答於作業結束時清除。[verify.py](verify.py) 以無模型參照的解壓器另行驗證，五筆包含重複、隨機、合成文章和奇數長度，檢查資料範圍、張量型別、指標無重疊、參數版本、鉤子、CPU 封包複製後的大小與有限值，並在同一台主機對照原版的還原耗時。

## 實際執行狀態

- 1021153 和 1021171 兩次啟動在取樣前失敗。前者未加入既有的 proxy 模組路徑，後者缺少該模組在 import 時讀取的命令列參數。已明確加入路徑與 `drift measure` 參數。這兩次無任何推論結果，重現時跳過。
- 使用 `drift measure` 時，先重建 search174 開發版。開發選出的 both 透過 `balanced174.inc` 獨立封裝，去除沒有使用的分支。單獨重建某版本後執行上述格式化，並依該檔案的 JSON 核對 SHA-256。Slurm 會在每個階段核對候選。
- 1021049 的 [audit.py](audit.py) 以 1020993 的重疊 96 題逐題核對大小和分數，並與原始 final 比較。第二版在 1021224 的 audit 將末參數改為 `none`，另以 [panel.py](panel.py) 合併完整驗證、三份替代格式、RULER 及五組邊界的報告確認版本一致。組合的 1,696 筆只用來核對每筆下限、記憶體與耗時，沒有合併不同題庫的 Performance。

