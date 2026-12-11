# heloise 分支：KV cache 壓縮版本

| 版本 | 資料夾 | 壓縮率 | 結果 |
|---|---|---|---|
| v62 | `v62/` | 15.8× | 官方 99.41；本地 B 95.9 / C 93.9 |
| v67 | `v67/`（做法見 `v67/README.md`） | 47.8× | 本地 B 97.0 / C 98.6 |

---

# v62 做法說明（官方：Performance 99.41、壓縮率 15.8×）

上傳檔案：`versions/v62/compress.py` 和 `versions/v62/assets.pt`（約 55 MB）。

## 一句話

所有 token 都保留，不丟 token，也不看問題。K、V 先轉到預先校正好的 PCA 座標，再用均勻步長量化，最後用 rANS 熵編碼壓縮。中文和英文各用一組校正參數，依 prompt 的中文字比例自動選用。

## 壓縮流程（compress）

1. **選語言。** 解碼 `info["input_ids"]`，計算中日韓字元占所有字母的比例。超過 20% 用中文組參數，否則用英文組。選擇結果以 1 個位元組（`lang`）存進壓縮物件。
2. **sink。** 前 4 個 token 不壓縮，直接存 bf16。
3. **K 的轉換。** 對每一層、每個 KV head：
   1. 先把 RoPE 轉回去，得到沒有位置旋轉的 K。
   2. 減去校正得到的平均值。
   3. 乘上每個維度的 query 能量權重 `sqrt(E[q²])`，讓 query 常用的方向保留較高精度。
   4. 投影到加權後的 PCA 基底。
4. **V 的轉換。** 減去平均值，再投影到 V 的 PCA 基底。
5. **量化。** 均勻步長純量量化（ECSQ）：
   - K 的步長是 1.9。
   - V 的步長是 2.35 × 該 head 的 V 均方根。
   - 四捨五入的偏移量 `rnd` 為 0.5。
6. **熵編碼。** 每個（層、K 或 V、head、PCA 維度）是一條獨立的符號流。
   - 每條流擬合一個廣義高斯分布，參數只有 lo、hi、mu、scale、shape 幾個數，存進壓縮物件。
   - 解碼端用同樣的參數重建一模一樣的頻率表。
   - 用 rANS 編碼，以 Triton kernel 平行處理，每 9 層一批。
7. 沒有丟任何 token，解壓縮後直接回傳完整長度的 K、V，不需要 mask。

## 解壓縮（decompress）

依 `lang` 選同一組參數，然後 rANS 解碼、乘回步長、從 PCA 座標轉回、加回平均值，K 再套回 RoPE。整個過程不呼叫模型。

## assets.pt：校正參數（和測資無關）

裡面有兩組參數，`en_*` 和 `zh_*`。每組都包含：

- K 的平均值，以及 query 加權後的 PCA 基底與特徵值
- V 的平均值和 PCA 基底
- 每個維度的 query 能量

校正資料：

- **英文組**：WikiText-103 訓練集，12 段 × 6144 token。
- **中文組**：上述英文 12 段，加上中文維基百科 12 段（共 24 段）。程式見 `calib_zw.py`。
- **沒有使用任何 LongBench 資料。** 之前試過用 LongBench 中文文章校正（v60、v61），因為可能違反「assets.pt 須與測資無關」的規定，已經棄用。

## 為什麼這樣設計

- **官方是先壓縮文章、再給問題**（prefill 只有文章），所以壓縮時看不到問題。依 query 決定保留哪些 token 的方法，在官方會大幅掉分。我們本地用這個模式重測，v39 從 98 掉到 85，官方只有 36.4。所以 v62 完全不依賴問題。
- **中文和英文的 KV 分布不同。** 只用英文校正時，中文題約 94%，其中 multifieldqa_zh 掉約 8%。中英文混合校正能補回中文，但英文多跳題會掉分（B 組 89.7%）。所以改成依語言分流，中英各用最適合的一組參數。

## 本地驗證（組員 ilsao 的測資，LongBench 官方計分，問題延後到 decode 時才給）

| 版本 | 壓縮率 | 留出 B | 留出 C |
|---|---|---|---|
| v62 | 15.77× | 95.9% | 93.9% |

官方結果是 99.41、15.8×。壓縮率完全吻合，本地分數比官方保守。

## 下一步：提升壓縮率

做法是在 v62 的量化之外，再丟掉不重要的 token：

- **選 token 的方式**：用組員的 KVzip 式「複誦前文」評分，不需要知道問題。所有層、所有 head 的 token 一起排名，只保留前 25–30%，回傳完整長度加 mask。
- **目前結果**：
  - v67：B 組 97.0%，47.8×
  - v69：B 組 98.9%，45.6×
- 兩者的 C 組和 A 組還在驗證中。

---

## 本目錄內容

| 路徑 | 內容 |
|---|---|
| `v62/compress.py`、`v62/assets.pt` | 官方提交版本，直接上傳這兩個檔案 |
| `v67/compress.py`、`v67/assets.pt`、`v67/README.md` | 全域 replay 選位＋量化版本，以及做法說明 |
| `data/il_{dev,A,B,C}.jsonl` | 依 `data/ids/{dev,A,B,C}-ids.json` 的題目 ID（取自組員 ilsao 的 `exp/asciibase64`：`bench/samples.json`、`bench/highrate/results/{heldout,confirmation,audit}-ids.json`），從 LongBench-v1 重建的 4×100 題。`ctx_end` 是文章在 prompt 中結束的字元位置，用來切出 prefill 段 |
| `data/ids/` | 題目 ID 清單（從組員分支複製過來） |
| `data/zh_h{1,2}.jsonl` | 額外的中文 80 題：multifieldqa_zh、dureader、passage_retrieval_zh、lsht 各 20 題 |
| `results/` | B、C 組的未壓縮基準，以及 v62、v67 的逐題輸出（`pred`、`ratio`、`time`） |
| `eval/harness.py` | 本地評分程式（模擬官方的兩階段流程） |
| `eval/rescore.py`、`eval/detail.py` | 用 LongBench 官方指標重算 performance，以及列出逐題差異 |
| `eval/gen_ilsao.py`、`eval/gen_longbench_zh.py` | 產生上面兩種測資的腳本 |
| `eval/calib_zw.py` | 中文組參數的校正腳本（英文 WikiText＋中文維基） |

## 重現評測

切點和組員 `exp/asciibase64` 分支 `bench/prompt_audit.py` 的 `original_delayed` 相同：prefill 只到文章結尾為止，跨越切點的 token 歸到後段。後面的指示和問題在解壓縮之後才逐個 token 餵進模型，最後 greedy 解碼。

```bash
export QWEN_PATH=/path/to/Qwen3-8B
# 1. 未壓縮基準
QSPLIT=1 python eval/harness.py --method <任一 compress.py> --baseline --data data/il_B.jsonl --out base_B.json
# 2. 壓縮版本
QSPLIT=1 python eval/harness.py --method v62/compress.py --data data/il_B.jsonl --out v62_B.json
# 3. LongBench 官方指標
#    需要另一個環境：pip install rouge jieba fuzzywuzzy numpy
#    並把 THUDM/LongBench 的 LongBench/metrics.py 與 LongBench/eval.py（改名為 eval_lb.py）放在 LONGBENCH_EVAL_DIR 目錄
LONGBENCH_EVAL_DIR=... python eval/rescore.py data/il_B.jsonl base_B.json v62_B.json
```

harness 印出的 `MEAN_SCORE` 是子字串比對的結果，只供參考。performance 請以 `rescore.py` 的結果為準。我們本地的 B 組未壓縮總分是 42.28，組員的 `bench/highrate/results/confirmation-reference.csv` 是 42.30，100 題中有 78 題分數完全相同。
