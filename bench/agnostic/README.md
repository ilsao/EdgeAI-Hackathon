# Qwen3-8B 延後提問的 KV 壓縮

[結果與限制](results/REPORT.md) · [彙總、雜湊及壓力測試](results/metrics.json) · [逐題分數與位元組數](results/samples.csv)

## 提交檔

選取同一列的兩個檔案，保留原檔名。兩者使用相同的 [PQ8 固定碼本](../../highrate/variants/pq8_220/assets.pt)。碼本來自專案既有的 96 篇獨立合成文章及程式碼校準流程，詳見[訓練程式](../highrate/train.py)和[校準紀錄](../highrate/results/training-hashes.json)。

| 版本 | 程式 | 固定參數 | 用途 |
| --- | --- | --- | --- |
| records | [compress.py](../../highrate/submissions/records/compress.py) | [assets.pt](../../highrate/submissions/records/assets.pt) | 對重複記錄額外做文章壓縮 |
| agnostic100 | [compress.py](../../highrate/submissions/agnostic100/compress.py) | [assets.pt](../../highrate/submissions/agnostic100/assets.pt) | 全部沿用原始文章 KV 選位，適合需保留原編號的用途 |

## 表示與取捨

1. 兩版只根據文章前綴作決策。壓縮時分塊重播文章，每塊最多 1,024 tokens，取前 8 個 tokens 作銜接。每個 KV head 的選位分數取同組四個 query heads 的最大注意力貢獻，按 value 經輸出投影的長度與該層輸入範數調整。數字及距它兩個位置以內的 token 分別加權至 2.5 倍與 1.6 倍，以減少多位數及鄰近文字分離。重播用的 hook 均在離開區塊前移除。
2. 每層每頭的前後各四個位置保留 BF16。中段在 36 層、8 個 KV heads 之間共用容量。K 先移除 RoPE，K、V 各自經中心化、PCA 和縮放，將 128 維交錯分到 16 個八維群組，每組用 256 個中心之一表示。每列另存兩個增益，以補償量化後的長度損失。K 的增益取原長與重建長度之比，V 取該比值的 0.75 次方，兩者都以 1/96 為單位存入 uint8。
3. 中段每個保留位置共 36 bytes，包括兩組 16-byte 索引、一個 int16 絕對位置與兩個 uint8 增益。先以原始容量除以 101.5 配置資料預算，預留給計數和序列化外框的空間。報分一律量測完整 torch.save 產物。還原端只讀固定碼本及封包，依原位置重施 RoPE，還原每個 head 的可見遮罩。
4. records 在壓縮程序中額外辨識規律的空行分隔記錄。連號長段落如有至少 15% 的重複正文，按首次出現順序每種完整正文保留一次，使用原有的連續欄位標頭重新排列。對具有一致標頭及相同短尾欄位名稱的多行表單，保留標頭、第二行與末欄。壓縮器可在內部對縮短的文章重做 prefill，將尾端對齊原始 RoPE 位置。每個保留位置的絕對座標都包含在封包中。這種有損表示可能遺失原段落編號、重複次數或表單中間的細節。未觸發時使用原始文章 KV。

## 測試邊界

[run.py](run.py) 沿用專案原版 LongBench-v1 模板與 original_delayed 切點。原本排在文章前的任務說明仍會出現在前綴。只在還原後送入文章後的問題與生成後綴。沒有跑完整問題可見的測試。

- prepare 按文章邊界切開同一條 chat template 序列。橫跨邊界的 token 歸在後綴。前綴與全長都必須在 4,096 至 16,384 之間。
- encode 程序只開啟前綴 ID 檔。逐題執行 prefill、壓縮並用 torch.save 寫到獨立二進位檔，量測實際長度。處理完一個分片的所有文章後退出。
- decode 程序重新載入模型。codec 以空的模型與 tokenizer 參照初始化，完成該篇所有候選的還原後才讀取該篇問題後綴。評測器採用原絕對位置、逐頭遮罩、greedy decoding、enable_thinking=False 及各任務原始生成上限。壓縮版沒有共用未壓縮版的第一個答案 token。
- score 程序使用各任務原版分數。Performance 以題目總分除以 BF16 總分再乘以 100。開發集以新生成的 BF16 逐題核對歷史結果。留出 A、B、C、D 各 100 題，按 ID、前綴長度與原始 KV 大小核對後沿用同設定的 BF16 基準。這些本地測試曾用於其他研究。A、B、C 也用來診斷此次基礎版，D 在 records 固定後才用於本輪驗證。

## 重跑

在已有專案模型、環境、LongBench 資料及歷史分片的 Slurm 主機上，從專案根目錄執行。目錄對照在 [run.py](run.py) 的 MANIFESTS。每次提交前確認可用分區與全專案占卡數。以下三批以相依條件串接，在沒有其他專案作業時最多同時占用 16 張 H200。

```bash
export KV_WORK=${KV_WORK:-/work/$USER/edgeai-kv}
mkdir -p logs/slurm
hostname
squeue -u "$USER"
sinfo -a -o '%P %a %G' | grep h200_256gpu
dev=$(BALANCE=1 FRESH=1 sbatch --parsable --array=0-15 bench/agnostic/job.sbatch dev records)
echo "$dev"
sinfo -a -o '%P %a %G' | grep h200_256gpu
test_job=$(BALANCE=2 sbatch --parsable --array=0-15 --dependency=aftercorr:$dev bench/agnostic/job.sbatch ABCD records)
echo "$test_job"
sinfo -a -o '%P %a %G' | grep h200_256gpu
audit=$(sbatch --parsable --array=4 --dependency=aftercorr:$test_job bench/agnostic/job.sbatch verify records)
echo "$audit"
```

用 `squeue -j "$test_job"` 查看狀態。日誌在 `logs/slurm/slurm-<job>_<shard>.out`，結果在 `$KV_WORK/agnostic/<job>/<shard>.json`。等分片全數完成後可用 `python bench/agnostic/report.py "$dev" "$test_job"` 彙整已完成的結果。設 `TASKS=1` 額外列出每類任務分數。若在新資料上沒有歷史分片，需要先按原版流程建立 BF16 參照。

[verify.py](verify.py) 以兩個程序測試序列化、資料型別、有限值、逐頭遮罩、模型參數版本、固定參數的記憶體位置與 hook 移除。[finalize.py](finalize.py) 另核對檔案雜湊、測試集重疊、兩種字串指標及分層配對重抽樣。實際作業 ID 及重建整份報告的指令收在[結果頁](results/REPORT.md)。
