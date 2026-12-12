# Slurm 紀錄

在 `25a-lgn02` 確認 Slurm 和隱藏分區 `h200_256gpu`。所有作業都用 [job.sbatch](job.sbatch)，名稱為 `test`，各陣列元素使用一張 H200。各階段串接，沒有與本專案其他作業同時超出 16 張的限制。日誌放在 [logs/slurm](../../logs/slurm/)。

| Job ID | 執行內容 | 日誌 |
| --- | --- | --- |
| 1020784 | 用 #864 原始配對分數模擬混合比例 | `slurm-1020784_0.out` |
| 1020787 | 建立實驗用程式並固定雜湊 | `slurm-1020787_0.out` |
| 1020792 | 64 題 dev 配對 | `slurm-1020792_<0–15>.out` |
| 1020816 | dev 彙總 | `slurm-1020816_0.out` |
| 1020819 | 96 題 validation 與同容量對照 | `slurm-1020819_<0–15>.out` |
| 1020835 | validation 彙總 | `slurm-1020835_0.out` |
| 1020838 | 封裝固定版與合成資料跨程序測試 | `slurm-1020838_0.out` |

## 重現

使用原本 `$KV_WORK` 下的模型、資料、固定 dev 的 1019548 分片及 [#864 配對實驗](../oj864/README.md) 1020686 分片。從專案根目錄操作。以下每一步都先核對叢集和空閒額度，確認上一個作業成功後執行下一個。重跑會以新作業 ID 寫出彙總，若需保留原檔可先備份本目錄的 results。重跑驗證會沿用同一份預先封存的程式與參數。

```bash
set -e
submit_mixed() {
    hostname
    sinfo -a
    squeue --all -u "$USER" -o '%i %T %M %o'
    local shards="$1"
    shift
    sbatch --parsable --array="$shards" bench/mixed/job.sbatch "$@"
}
submit_mixed 0 simulate
submit_mixed 0 build
submit_mixed 0-15 experiment dev
# 更新為上一步實際回傳的 job ID
submit_mixed 0 report dev 1020792
submit_mixed 0-15 experiment validation
# 更新為上一步實際回傳的 job ID
submit_mixed 0 report validation 1020819
submit_mixed 0 verify
```

每個分片分開執行 prepare、encode、decode 和 grade。實驗使用一個完整主封包，附加資料依對照組替換，還原前從磁碟載入。所有逐題資訊均以 `torch.save` 計費。對應解碼資料完全相同時共用生成結果，其他情形逐一 greedy 生成。原模型、原本的 `highrate/submissions/final` 和實驗程式相互獨立。研究版的線上選參腳本見 [methods.inc](methods.inc)，交付版只保留固定倍率的尾段機制。
