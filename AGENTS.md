# Qwen3-8B KV Cache 壓縮黑客松

## 本專案的 Slurm 作業指引

- 每次準備執行運算作業前，在**實際執行主機**確認是否使用 Slurm。可查看主機的叢集說明，或以 `sinfo` 查詢分區。
- 若主機使用 Slurm，模型推論、GPU 測試及效能評測一律用 `sbatch` 提交。記錄提交時回傳的 Job ID 與日誌路徑，以便用 `squeue -j <job_id>` 查詢狀態並查閱輸出。
- 已確認使用 Slurm 時，若找不到 `sbatch` 或提交失敗，回報主機與錯誤訊息。請勿改在登入節點直接啟動運算。

## 競賽目標與評分

以下競賽規格依據附件《KV Cache Compression Hackathon · Qwen3-8B》。公開與隱藏測資的輸入長度皆為 4k–16k tokens。目標是在保留長文本回答能力的前提下，提高 KV cache 壓縮率。

- **Performance** 為壓縮後各題得分總和除以未壓縮基準的得分總和，再乘以 100。評測固定使用 `enable_thinking=False` 與 greedy decoding。
- **排名**要求 Performance 至少達 95。合格後優先比較壓縮率（至小數點後兩位），相同時以 Performance 較高者優先。隱藏測資 Performance 低於 60 另有扣分。
- **壓縮率**為所有測資的原始 bf16 KV 總位元組數，除以所有 `compress()` 回傳物件經 `torch.save` 序列化後的總位元組數。單筆物件序列化後超過該筆原始 KV 大小的兩倍，評分即失敗。

## KVCompressor 介面與程序邊界

評分器先在同一程序完成所有測資的 prefill、壓縮與序列化，再結束該程序。還原程序會重新載入模型、建立新的 `KVCompressor`，逐筆還原並生成答案。

| 介面 | 輸入與要求 |
| --- | --- |
| `__init__(self, model, tokenizer)` | 每個程序載入模型後各呼叫一次。以確定性方式建立固定參數。若使用 `assets.pt`，在此依 `__file__` 定位同目錄檔案並讀取。固定參數不計入壓縮大小。 |
| `observe_prefill(self, layer_idx, hidden_states, queries, keys, values)`（選用） | 每層 attention 完成後呼叫一次，可累積統計量。層索引為 0–35。令 `S` 為輸入長度，hidden states 形狀為 `[1, S, 4096]`，queries 為 `[1, 32, S, 128]`，keys 與 values 各為 `[1, 8, S, 128]`。 |
| `compress(self, kv, queries, info)` | `kv` 含 36 層，每層是一對形狀皆為 `[1, 8, S, 128]` 的 CUDA bf16 key、value。每層 queries 是已套用 RoPE 的 `[1, 32, W, 128]` 張量，取最後 `W` 個 token。`query_window` 預設為 64，正值時 `W = min(query_window, S)`，非正值時取全長。`info` 提供輸入 token IDs 與上下文長度等資訊。回傳物件必須可用 `torch.save` 序列化。 |
| `decompress(self, compressed)` | 回傳含 36 個元素的 list。每層為 `(key, value)` 或 `(key, value, mask)`。key、value 形狀皆為 `[1, 8, L, 128]`，評分器會轉為 bf16。各層可取不同的 `L`，但須滿足 `1 ≤ L ≤ S`。選用的 mask 為形狀 `[1, 8, L]` 的布林張量，`True` 表示該 head 可見，補齊位置設為 `False`。 |

## 繳交格式與評測環境

- 必繳 UTF-8 編碼的 `compress.py`（上限 1 MiB），其中須定義 `KVCompressor`。可另附 `assets.pt`（上限 100 MiB）。繳交時僅接受這兩個檔名。
- 評測使用 Python 3.13.5。除標準函式庫外，允許直接匯入的套件為 `torch 2.11.0+cu128`（CUDA 12.8）、`triton 3.6.0`、`transformers 4.57.6`、`tokenizers 0.22.2`、`safetensors 0.8.0`、`accelerate 1.16.0`、`huggingface_hub 0.36.2`、`numpy 2.5.5`。禁止相對匯入、動態匯入及直接匯入未列出的相依套件。
- 評測全程離線，GPU 為 NVIDIA RTX 5090（32 GB），模型約占 16.4 GB。
- **單題上限 60 秒**，合計 prefill、觀測、壓縮、序列化、還原與解碼時間。兩個程序載入模型及執行初始化的時間不計入單題時限。
- **總時限為題數 × 60 秒**，包含兩次模型載入與初始化。附件所列即時排行榜共 30 題，總時限為 30 分鐘。

## 競賽實作限制

- 禁止修改模型權重。`self` 可保存模型或模組本身，但不得保存權重張量的參照（包括 `weight.data` 或其 view）。
- `compress()` 可執行模型並暫時註冊 hook，離開前須全部移除。`__init__()`、`compress()`、`decompress()` 結束時均不得殘留模組或全域 hook。
- `decompress()` 禁止呼叫模型或任何子模組，也禁止使用模型權重運算，包括以輸入 token IDs 重跑 prefill。
- 還原僅能使用序列化物件及初始化時建立的固定參數。將還原所需的逐題資訊全部放入壓縮物件。不可透過全域變數、檔案、GPU 或其他程序傳遞 KV 資訊。
- `assets.pt` 僅可包含與測資無關的通用參數，例如以自有校準文字訓練的 codebook。禁止另行讀取測資、取得標準答案或寫死答案。

### H200 作業範本

本專案同時最多使用 16 張 H200。以 `sinfo -a` 查閱隱藏分區。請使用下列配置與計時格式，job name 一律為 `test`。

```bash
#!/bin/bash
#SBATCH --job-name=test
#SBATCH --account=ACD115198
#SBATCH --partition=h200_256gpu
#SBATCH --nodes=1
#SBATCH --cpus-per-task=8
#SBATCH --gpus-per-node=1
#SBATCH --time=4:00:00

source $HOME/.bashrc

echo "========================================"
echo "Start Time: $(date '+%Y-%m-%d %H:%M:%S')"
echo "========================================"
START_TIME=$(date +%s)

# 在這裡執行作業

END_TIME=$(date +%s)
echo "========================================"
echo "End Time: $(date '+%Y-%m-%d %H:%M:%S')  "
echo "Total Cost: $((END_TIME - START_TIME)) s"
echo "========================================"
```
