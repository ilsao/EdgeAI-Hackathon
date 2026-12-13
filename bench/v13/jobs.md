# v13 作業與重現

在專案根目錄執行，使用 [AGENTS.md](../../AGENTS.md) 的分區與帳號。本次主機為 `25a-lgn02`。每次提交前確認主機與 `sinfo -a`、`squeue --all`。所有推論、GPU 測試及報表都用 `sbatch`，每片一張 H200，全專案同時最多 16 張。所有日誌路徑均為 `logs/slurm/slurm-<陣列 ID>_<片號>.out`。單片作業為第 0 片。

| 陣列 ID | 用途 | 程式或產物 |
|---|---|---|
| 1029318、1029340 | 200 題，三版本、SDPA 與手寫 GQA，16 片及彙整 | [dev.json](results/dev.json) |
| 1029333、1029335 | v13_exact 和 v13_joint 的單版壓測 | [v13_exact](results/v13_exact-stress.json)、[v13_joint](results/v13_joint-stress.json) |
| 1029350、1029351 | 600 題，三版本、SDPA，16 片及彙整 | [replication.json](results/replication.json) |
| 1029374、1029410 | 離線報表、歷史觀測排序檢查 | [圖表](../oj_proxy/results/index.html)、[calibration.json](results/calibration.json) |
| 1029516、1029528、1029530、1029726 | 英文 LongBench 抽題、16 片推論、彙整和逐類排除診斷 | [題號](results/lb-plan.json)、[lb.json](results/lb.json) |

## 重現

需先備妥 [OJ proxy 工作區](../oj_proxy/jobs.md)與其 `dev`、`replication` 清單。程式在建置時核對基準及 spectrum197 的雜湊。以下兩個建置器只產生 Python 原始碼和複製固定資產。若目的地已有相同檔案，會檢查一致性，遇到不同內容時會停止。

```bash
python3 bench/v13/build_exact.py
python3 bench/v13/build_joint.py
```

以下範例依序執行，各陣列完成後才送下一個。記錄每次回傳的 ID，可用 `squeue --all -j JOB_ID` 查看。確認叢集有 Slurm 後若 `sbatch` 不可用或遭拒，記錄主機與錯誤，勿轉到登入節點推論。

```bash
set -eo pipefail
export KV_WORK=${KV_WORK:-/work/$USER/edgeai-kv}
mkdir -p logs/slurm
submit_v13_job() {
    hostname >&2
    sinfo -a -h -o '%P %D %t' | grep '^h200_256gpu ' >&2 || return 1
    squeue --all -u "$USER" -o '%i %M %b %Z' >&2
    sbatch --wait --parsable "$@" | tee -a logs/slurm/v13-jobs.txt
}
job=bench/v13/job.sbatch
for split in dev replication; do
    id=$(submit_v13_job --array=0-15 "$job" run "$split" v13_joint)
    submit_v13_job --array=0 "$job" summarize "$split" "${id%%;*}"
done
for name in v13_exact v13_joint; do
    submit_v13_job --array=0 "$job" stress "$name"
done
submit_v13_job --array=0 "$job" lbplan
id=$(submit_v13_job --array=0-15 "$job" lb_run)
submit_v13_job --array=0 "$job" lbsummary "${id%%;*}"
submit_v13_job --array=0 bench/oj_proxy/job.sbatch viewer
submit_v13_job --array=0 "$job" calibrate
```

`calibrate` 將已凍結的五版[歷史對照](../oj_proxy/jobs.md)與本次三個版本按 ID 配對，需要兩套報表和原始分片都存在。若 BF16 分數逐題不同，會列出不一致題數並停止該切分的排名比較。所有評測的題目 ID、切分雜湊、程式版本和分片數須吻合。基礎設施中斷時可單獨重跑該片，將彙整命令的作業參數寫成 `JOB_ID,片號:補跑ID`。工作區的原始分片位於 `$KV_WORK/oj-proxy-v1/v13/` 和 `$KV_WORK/oj-proxy-v1/v13-lb-runs/`，僅含得分與診斷值。
