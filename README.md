# exp/dxnn1u — v4a：plus3 選 token ＋ 熵編碼量化

**OJ（2026-12-12）：44.79x、performance 95.31（及格）**
平均保留 token 比例 15.00%，每題 compress + decompress 平均 3.23 秒，評分總時間 264.7 秒。

只要上傳根目錄的 `compress.py`，**不需要 assets.pt**。
`sha256 5d18f677b08bdc5f3f9527952bcab4197cf41ecf62ad60a4afebed4aa38b809f`

## 方法

### 1. 選 token：沿用 exp/asciibase64 的 plus3_fast

- 用 KVzip+ 的 replay 打分（`scorer: "tm"`）：context 每 1024 個 token 切成一段，接上「重複前文」的指令、8 個 token 的提示和 assistant header，讓模型「背誦」這一段。
- 分數 = attention 機率 × ‖W_O v‖ / ‖h‖，取 GQA head 和 replay query 中的最大值。
- 所有層和 head 的分數放在一起取 top-k，保留 15%；開頭 4 個和結尾 8 個 token 一定保留。
- 移植版跟原始程式在 6 題上逐位元相同：分數差 0，挑出的 token 100% 一致（`tools/tm_match.py`）。
- 不看問題，因為 OJ 在 decompress 之後才給問題。

### 2. 量化：換成我們的 codec（壓縮率的提升來自這裡）

- **K**：反轉 RoPE 之後，在 query 能量加權的空間做均勻量化（`qw`，步長 0.5 × rms）。decompress 時再套回 RoPE。
- **V**：每個 token 先除以自己的 RMS（fp16），再依 (head, channel) 做均勻量化（`ecsq`，步長 0.7 × σ）。
- **開頭 4 個、結尾 8 個保留的 token**：存原始 bf16（`edge_raw [4, 8]`）。改成量化之後，2wikimqa 和 lcc 會明顯掉分。
- 量化後的整數用 **rANS**（Triton，無損）編碼，每個 (head, channel) 有自己的 16 類機率表。所有資料打包成一個 uint8 tensor，避免每個 tensor 幾百 bytes 的格式開銷。
- decompress 回傳 L = S 加上 per-head mask，沒有保留的位置被 mask 遮住。

跟 plus3 的 3-bit min-max ＋ zlib 比：

| | 相對誤差 K | 相對誤差 V | 每個保留的值 |
|---|---|---|---|
| plus3（3-bit ＋ zlib） | 0.024 | 0.041 | 約 3.4 bit |
| v4a | **0.019** | **0.039** | **約 2 bit** |

誤差更小，bytes 卻少了大約 30%。

## 本地結果

評測集 `mix`：LongBench-v1 英文 16 種題型各 40 題，加上中文 5 種題型 733 題，長度 4k–16k，問題延後給（`--defer-question --mode recompute`）。表中的分數是相對未壓縮的 performance。

| 設定 | 壓縮率 | contains | exact | F1 | 英文各題型平均 |
|---|---|---|---|---|---|
| **v4a** | **44.6x** | 94.5 | 90.8 | 96.5 | 101.8 |
| plus3 原版 | 31.3x | 93.9 | 87.6 | 95.5 | 103.4 |
| 打分換成我們的 KVzip+（量化相同） | 44.8x | 90.0 | 86.6 | 93.2 | 92.1 |
| v4a 留 12.5% | 52.8x | 85.5 | 83.0 | 89.8 | — |
| v4a 留 10% | 64.6x | 75.5 | 71.4 | 79.9 | — |

各指標的意思：

- **contains**：答案字串有沒有出現在輸出裡。
- **exact**：輸出跟答案完全相同。
- **F1**：輸出跟答案的字詞重疊程度。
- **英文各題型平均**：英文 16 種題型各自算 performance 再平均。

本地評測的壓縮率預測很準（44.6x，OJ 44.79x），但分數預測不了 OJ。以下這些都在 mix 上試過，結果是更差或沒有幫助：

- PCA 投影後再量化
- 依長度調整保留比例
- 只放寬 K 的量化步長
- 「軟性 eviction」：沒保留的 token 改用低精度保存，不直接丟掉
- V 的 RMS 改用 8-bit 存

## 本地檢查與評測

```bash
python harness/checks.py                          # import 白名單、殘留 hook、self 裡的權重、確定性、形狀
python tools/edge_check.py                        # 極端長度 S = 1–32000
python harness/baseline.py --data data/mix.jsonl  # 未壓縮的 reference
python harness/run.py --name v4a --data data/mix.jsonl --defer-question --mode recompute
python harness/score.py --name v4a --data data/mix.jsonl
python tools/mixscore.py v4a                      # 各題型的相對分數
python tools/tm_match.py --ours compress.py --theirs <plus3 目錄>/compress.py   # 移植比對
```

- `harness/run.py` 預設用兩個 process：壓縮程序和還原程序之間只透過 `torch.save` 的檔案傳資料。還原程序會把模型權重清空，呼叫到模型就報錯，用來模擬 OJ 的 decompress 限制。
- `tools/prun.py --gpus N -- <run.py 參數>` 可以把同一組設定分給多張 GPU 跑。
- `data/build_eval.py` 會建立評測集，需要事先下載 LongBench 到 `data/raw/longbench`，wikitext 則從 `$HF_HOME` 讀取。
