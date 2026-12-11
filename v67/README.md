# v67 做法說明（本地：B 97.0% / C 98.6%，壓縮率約 47.8×）

上傳 `v67/compress.py` 和 `v67/assets.pt`。`assets.pt` 和 v62 是同一個檔案。

## 一句話

用「複誦前文」評估每個 token 的重要性，這一步不需要知道問題。把所有層、所有 head、所有位置放在一起排名，只保留最重要的 30%；保留下來的 K、V 用和 v62 相同的 PCA 轉換、均勻量化和 rANS 熵編碼壓縮。解壓縮回傳完整長度的 K、V 加上 mask，被丟掉的位置 mask 為 False。

## 壓縮流程（compress）

1. **選語言**：和 v62 相同，依中文字比例選英文或中文那組校正參數，結果用 1 個位元組記下。
2. **算重要性（KVzip 式 context replay，參考組員 ilsao 的實作）**
   1. 把文章切成每段 1024 token。
   2. 每段組成以下輸入，接在已 prefill 好的完整 KV cache 後面做一次 forward：
      > `"\n\nRepeat the preceding passage exactly, starting here:\n"`＋前一段的最後 8 個 token＋`"<|im_end|>\n<|im_start|>assistant\n"`＋這一段原文
   3. forward 時在每層 attention 掛暫時的 hook，計算複誦用的 query 對該段原文 K 的注意力。每個位置取最大值，再乘上「這個 V 經過 o_proj 之後的能量 ÷ 殘差範數」（output-sensitive 加權）。
   4. 每個（層、KV head、位置）都得到一個分數。hook 用完就全部移除。
   5. o_proj 權重只在壓縮時暫時拿來計算，不會存進 assets，也不會傳給解壓縮。
3. **全域選位**
   - 每個 head 的最後 16 個位置一定保留。
   - 每個 head 至少保留自己最高分的 2%。
   - 其餘依分數在 36 層 × 8 head × 全部位置一起取前 30%。
   - 重要的 head 會自動多留，不重要的少留。
   - 每層的保留位置用 1 bit/位置/head 的 bitmap 存起來。
4. **sink**：前 4 個 token 存原始 bf16。
5. **量化**：保留的位置做和 v62 相同的 PCA 轉換、ECSQ 量化，K 步長 1.9，V 步長 2.35 × 該 head 的 V 均方根。
6. **熵編碼**
   - 同一層的 8 個 head 依序接成一串。
   - 以「head 編號」當作 rANS 的 tier，所以每個（層、K 或 V、維度、head）各有自己的廣義高斯機率模型。
   - 每 9 層合成一批，用 Triton 平行編碼。長度不足的層補上 tier 0 填充列，填充列全為 0，幾乎不佔位元。

## 解壓縮（decompress）

1. 依 bitmap 還原每個 head 的保留位置。
2. rANS 解碼，從 PCA 座標轉回，K 套回 RoPE。
3. 放回原本的位置，回傳 `(k, v, mask)`：長度是原本的完整長度，被丟掉的位置 k、v 為 0，mask 為 False。
4. 整個過程不呼叫模型。

## 時間

在 RTX A6000、和其他工作共用 GPU 的情況下，13k token 的 prefill、replay、壓縮和解壓縮合計約 17 秒，主要花在 replay。RTX 5090 大約快 2–3 倍。

## 結果（組員測資，問題延後到 decode、LongBench 官方計分）

| 版本 | 保留比例 | 選位方式 | B | C | 壓縮率 |
|---|---|---|---|---|---|
| v62 | 100% | 不丟 token | 95.9 | 93.9 | 15.8× |
| v64 | 30% | 每個 head 平均分配 | 89.0 | 94.0 | 47.6× |
| v65 | 45% | 每個 head 平均分配 | 90.9 | 100.8 | 32.8× |
| **v67** | **30%** | **全域（層 × head × 位置）** | **97.0** | **98.6** | **47.8×** |
| v68 | 20%（kd1.3/vd1.6） | 全域 | 93.7 | — | 50.9× |
| v69 | 25%（kd1.5/vd1.8） | 全域 | 98.9 | 測試中 | 45.6× |

改成全域分配之後，musique 這類多跳問答從 8% 回到 100%。這是 v64 到 v67 的關鍵差別。

逐題輸出在 `results/ilB_v67.json`、`results/ilC_v67.json`。
