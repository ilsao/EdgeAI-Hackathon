# 重跑與驗收

在專案根目錄執行。依 [AGENTS.md](../../AGENTS.md) 在實際主機每次送件前確認分區及全專案 H200 用量。本次主機為 `25a-lgn02`。只在 Slurm 節點推論、測試與計分。每個陣列元素使用一張 H200，所有陣列合計同時最多 16 張。使用 `squeue --all -j JOB_ID` 查詢，日誌一律為 `logs/slurm/slurm-<JobID>_<rank>.out`。單片作業的 rank 為 0，除非另有標示。

## 準備環境

工作區預設為 `/work/$USER/edgeai-kv`，含專案既有的 Python 3.13 環境 `env`、Qwen3-8B `model`、舊題幹和語料 `data`、`ruler`、`response175`。歷史回歸另需 `rate174` 封存分片與合併日誌。以 [download.sh](download.sh) 取得三個固定版本的公開來源檔並驗證雜湊。已備齊時全程可離線執行。資料、分片和暫存檔在工作區或節點的暫存目錄，專案只存雜湊與統計。

```bash
export KV_WORK=${KV_WORK:-/work/$USER/edgeai-kv}
mkdir -p logs/slurm
bash bench/oj_proxy/download.sh
```

## 一次重跑一個切分

以下依序等待前一個作業結束。建置時會核對既有版本鎖，更新資料或評分程式時應另存版本，不能把不同版本的分片合併。首次準備後可跳過 prepare。下載與建置不需要提交到 OJ。

```bash
set -e
submit_proxy_job() {
    hostname >&2
    sinfo -a -h -o '%P %D %t' | grep '^h200_256gpu ' >&2 || return 1
    squeue --all -u "$USER" -o '%i %M %b %Z' >&2
    sbatch --wait --parsable "$@" | tee -a logs/slurm/oj-proxy-jobs.txt
}
set -o pipefail
job=bench/oj_proxy/job.sbatch
submit_proxy_job --array=0 "$job" prepare
submit_proxy_job --array=0 "$job" check
submit_proxy_job --array=0 "$job" regression
split=dev
delayed=$(submit_proxy_job --array=0-15 "$job" run "$split" delayed)
prompt=$(submit_proxy_job --array=0-15 "$job" run "$split" prompt)
submit_proxy_job --array=0 "$job" report "$split" "${delayed%%;*}" "${prompt%%;*}"
```

開發集和複驗集使用相同流程，複驗時改用 `split=replication`。盲測不在這個流程內。若某片在模型載入等基礎設施階段中斷，僅重跑該片，報表參數格式為 `主陣列ID,片號:補跑ID`。只跑一種提問時機時可把另一個 ID 填成 `-`，此時不產生混合結果。每次彙整都會對該切分的 JSON 重新寫檔，應保留舊版作業與其資料鎖。

## 作業紀錄

| 用途 | 作業 | 說明 |
|---|---|---|
| 舊回歸和新清單 | 1028947、1028939 | [原始分片核對](results/regression.json)、[來源和切分](results/manifest.json) |
| 開發集延後 | 1028958 | 16 片 |
| 開發集完整 | 1028979、1029215 | 1028979 的第 15 片在 25a-hgpn149 載入時另一程序占用 128 GiB，第一次重試 1029142_15 因節點異常緩慢而在計分前停止，最終採 1029215_15 |
| 評分單元測試 | 1029009 | [檢查程式](check.py) |
| 開發集彙整 | 1029216 | `report dev 1028958 1028979,15:1029215` |
| 複驗延後 | 1029170 | 16 片 |
| 複驗完整 | 1029217 | 基準改為 v13 後，取消尚未開跑的舊版完整提問複驗 |
| 複驗彙整 | 1029339 | `report replication 1029170 -` |
| 離線圖表 | 1029228 | `sbatch --array=0 bench/oj_proxy/job.sbatch viewer` |

先前依賴失敗分片的排程 1029012、1029013、1029014、1029029、1029121、1029157 在啟動前取消。基準更新後同時撤下與 1029217 相依的 1029229、1029235、1029236，改跑 [v13 評測](../v13/README.md)。實際執行時按分片相依交錯安排，保證專案內同時最多 16 張。壓縮器開發及壓測記錄另見 [tradeoff](../tradeoff/README.md)。

1029142_15 在 25a-hgpn008 首題的五個版本共用 prefill 並依序完成壓縮和 BF16 生成，共 165.53 秒。第二題超過 60 秒仍未完成。當時重試節點讀取模型也需 46 秒。1029215_15 在 25a-hgpn013 的相同前兩題各為 25.44、19.14 秒。以上僅為異常節點的執行診斷，包含多個版本，不能當作單版的單題比賽時間。未從中斷分片選取任何答案。
