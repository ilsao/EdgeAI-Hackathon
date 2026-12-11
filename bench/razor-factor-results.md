# 四組 RazorAttention 壓縮實驗

原版 LongBench-v1 同一批 100 題。文章 prefill 後壓縮並寫入磁碟，另啟程序還原後才接上原版後綴。Qwen3-8B 關閉 thinking 並使用 greedy decoding。

| 配置 | 得分總和 | Performance | 壓縮率 | 段落檢索 /10 |
|---|---:|---:|---:|---:|
| 完整 bf16 | 35.17 | 100.00% | 1.00× | 10.00 |
| RazorAttn + PuzzleKV | 33.77 | 96.02% | 3.67× | 10.00 |
| RazorAttn + MixKVQ | 34.68 | 98.62% | 10.34× | 10.00 |
| A · RazorAttn + PuzzleKV + INT4 | 32.80 | 93.26% | 9.17× | 10.00 |
| B · RazorAttn + PuzzleKV + MixKVQ | 32.74 | 93.10% | 11.47× | 10.00 |
| C · CompressKV 90% + RazorAttn + MixKVQ | 33.31 | 94.71% | 10.82× | 10.00 |
| D · CompressKV 90% + RazorAttn + PuzzleKV + MixKVQ | 34.56 | 98.26% | 11.96× | 10.00 |

Performance 以完整 bf16 的得分總和為分母。壓縮率為原始 KV 總位元組除以 torch.save 回傳物件的總位元組。

| H200 配置 | 壓縮＋還原平均秒 | 全流程平均秒 | 全流程最大秒 | 超過 60 秒 | 峰值 GiB |
|---|---:|---:|---:|---:|---:|
| A · RazorAttn + PuzzleKV + INT4 | 4.75 | 10.20 | 31.03 | 0/100 | 22.05 |
| B · RazorAttn + PuzzleKV + MixKVQ | 5.35 | 10.71 | 32.04 | 0/100 | 22.05 |
| C · CompressKV 90% + RazorAttn + MixKVQ | 4.18 | 9.52 | 30.89 | 0/100 | 21.34 |
| D · CompressKV 90% + RazorAttn + PuzzleKV + MixKVQ | 5.39 | 10.75 | 32.29 | 0/100 | 21.34 |

配對比較使用依任務分層的 10,000 次 bootstrap。Performance 差值以百分點表示。

| 比較 | Performance 差值 | 95% 區間 | 壓縮率差值 |
|---|---:|---:|---:|
| A · RazorAttn + PuzzleKV + INT4 對 RazorAttn + PuzzleKV | -2.76 | [-7.37, +1.03] | +5.51× |
| B · RazorAttn + PuzzleKV + MixKVQ 對 A · RazorAttn + PuzzleKV + INT4 | -0.16 | [-8.17, +6.72] | +2.30× |
| C · CompressKV 90% + RazorAttn + MixKVQ 對 RazorAttn + MixKVQ | -3.91 | [-12.57, +4.77] | +0.48× |
| D · CompressKV 90% + RazorAttn + PuzzleKV + MixKVQ 對 B · RazorAttn + PuzzleKV + MixKVQ | +5.16 | [-1.15, +12.90] | +0.49× |
| D · CompressKV 90% + RazorAttn + PuzzleKV + MixKVQ 對 C · CompressKV 90% + RazorAttn + MixKVQ | +3.55 | [-11.77, +17.45] | +1.15× |

## 配置與產物

- 四組共用 77/288 個 retrieval heads 與 Razor 中段均值補償。全都使用 DEFLATE level 1 無損封裝。
- A、B、D 用 32-token 頁及 K/V rank 16/14。首尾頁維持 bf16，左因子沿每個 rank 分量量化為 INT4。A 的右因子使用 INT4。B、D 的 K 右因子以原 GQA queries 和原始頁面 K 通道範圍排序，對 6/38/84 個通道分別使用 bf16/INT4/INT2，V 右因子按 64 通道一組使用 INT2。
- C、D 的 90% 指 Razor 之前的跨層平均保留率。凍結 D 校準後按 head 選位，使用最近 32 個前綴 queries，保留末 8 個 token，滿額層的剩餘預算分配給其餘層。C 直接對 Razor 後的稠密 KV 做既有 MixKVQ；各層後綴 RoPE 位置仍沿用原文。

評測作業 `1012196`。逐題資料位於 `/work/asciibase64/edgeai-kv/razor_factor/1012196/original_delayed`。日誌位於 `/home/asciibase64/EdgeAI/EdgeAI-Hackathon/logs/slurm/slurm-1012196_<0–15>.out`。

- A · RazorAttn + PuzzleKV + INT4 的提交檔為 `diagnostic_submissions/razor_puzzle_int4/compress.py` 與同目錄的 `assets.pt`。
- B · RazorAttn + PuzzleKV + MixKVQ 的提交檔為 `diagnostic_submissions/razor_puzzle_mix/compress.py` 與同目錄的 `assets.pt`。
- C · CompressKV 90% + RazorAttn + MixKVQ 的提交檔為 `diagnostic_submissions/compress90_razor_mix/compress.py` 與同目錄的 `assets.pt`。
- D · CompressKV 90% + RazorAttn + PuzzleKV + MixKVQ 的提交檔為 `diagnostic_submissions/compress90_razor_puzzle_mix/compress.py` 與同目錄的 `assets.pt`。
