# v13_r180 的評測能重現到哪一步？

[指定提交](https://github.com/ilsao/EdgeAI-Hackathon/tree/11033b57f74cf15ef73c2ad68400e3e7c40db18f)的 [v13 紀錄](https://github.com/ilsao/EdgeAI-Hackathon/blob/11033b57f74cf15ef73c2ad68400e3e7c40db18f/submissions/v13_r180/README.md#L1-L15)列出 OJ **180.36×、Performance 96.16，已過門檻**。可用這版作為新實驗的對照。倉庫未附 OJ 逐題結果，本次為原始碼查核，無法從本地數字驗算 96.16。

## 可查證的版本與結果

- 使用 `submissions/v13_r180/` 下的 `compress.py` 和 `assets.pt`，以 v13 紀錄的 SHA-256 核對。兩版資產的 Git blob 相同，程式只差一行。一般與緊縮模式的預算除數由 [1752、1780](https://github.com/ilsao/EdgeAI-Hackathon/blob/11033b57f74cf15ef73c2ad68400e3e7c40db18f/submissions/v12_f176vf100/compress.py#L368) 降至 [1712、1740](https://github.com/ilsao/EdgeAI-Hackathon/blob/11033b57f74cf15ef73c2ad68400e3e7c40db18f/submissions/v13_r180/compress.py#L368)，讓殘差列可用更多位元組。[根目錄的 mix 實驗](https://github.com/ilsao/EdgeAI-Hackathon/blob/11033b57f74cf15ef73c2ad68400e3e7c40db18f/README.md#L36-L45)屬於 v4a。
- 延後提問、雙程序下，作者記錄的 BF16 答對轉答錯題數如下。題數只見於 [v12 紀錄](https://github.com/ilsao/EdgeAI-Hackathon/blob/11033b57f74cf15ef73c2ad68400e3e7c40db18f/submissions/v12_f176vf100/README.md#L10-L14)，[v13 紀錄](https://github.com/ilsao/EdgeAI-Hackathon/blob/11033b57f74cf15ef73c2ad68400e3e7c40db18f/submissions/v13_r180/README.md#L7-L10)未列題號、評分函式、BF16 答對數及轉對數，無法確認兩版逐題配對。即使同題，單看轉錯數也推不出 Performance。

| 資料集 | v12 所列題數 | v12 轉錯 | v13 轉錯 |
| --- | ---: | ---: | ---: |
| lbx | 531 | 22 | 22 |
| il | 222 | 6 | 9 |
| RULER | 280 | 11 | 10 |

## 重建限制

**資料。** [建置程式](https://github.com/ilsao/EdgeAI-Hackathon/blob/11033b57f74cf15ef73c2ad68400e3e7c40db18f/data/build_eval.py#L17-L32)讀取本地 LongBench 與 WikiText-2 Arrow，按完整聊天模板篩選 4,000–16,000 tokens。[lbfull](https://github.com/ilsao/EdgeAI-Hackathon/blob/11033b57f74cf15ef73c2ad68400e3e7c40db18f/data/build_eval.py#L307-L330) 會依現有 dev3 檔排除樣本。[舊版建置器](https://github.com/ilsao/EdgeAI-Hackathon/blob/11033b57f74cf15ef73c2ad68400e3e7c40db18f/data/build_eval.py#L220-L229)未保存延後切分所需的 `lb_id`。[建置入口](https://github.com/ilsao/EdgeAI-Hackathon/blob/11033b57f74cf15ef73c2ad68400e3e7c40db18f/data/build_eval.py#L372-L396)未列出 lbx、il 或上述 280 題的抽樣流程。[原始資料、JSONL 和結果](https://github.com/ilsao/EdgeAI-Hackathon/blob/11033b57f74cf15ef73c2ad68400e3e7c40db18f/.gitignore#L19-L22)未隨提交提供，也找不到重算 TF-KL 的程式。可重建相似題型，無從確定原題集。

**解碼。** [雙程序](https://github.com/ilsao/EdgeAI-Hackathon/blob/11033b57f74cf15ef73c2ad68400e3e7c40db18f/harness/run.py#L149-L159)預設啟用，須[指定 v13 檔案](https://github.com/ilsao/EdgeAI-Hackathon/blob/11033b57f74cf15ef73c2ad68400e3e7c40db18f/harness/run.py#L119-L135)。`--defer-question` 依[完整分詞後的字元偏移](https://github.com/ilsao/EdgeAI-Hackathon/blob/11033b57f74cf15ef73c2ad68400e3e7c40db18f/harness/lib.py#L301-L340)切開前後段，[部分指令](https://github.com/ilsao/EdgeAI-Hackathon/blob/11033b57f74cf15ef73c2ad68400e3e7c40db18f/data/build_eval.py#L166-L172)仍在前段。兩種 [mode 都會餵入後段](https://github.com/ilsao/EdgeAI-Hackathon/blob/11033b57f74cf15ef73c2ad68400e3e7c40db18f/harness/run.py#L95-L105)，預設[逐 token 解碼](https://github.com/ilsao/EdgeAI-Hackathon/blob/11033b57f74cf15ef73c2ad68400e3e7c40db18f/harness/lib.py#L248-L258)，可選 [HF 整段輸入](https://github.com/ilsao/EdgeAI-Hackathon/blob/11033b57f74cf15ef73c2ad68400e3e7c40db18f/harness/lib.py#L367-L395)。[BF16 基準](https://github.com/ilsao/EdgeAI-Hackathon/blob/11033b57f74cf15ef73c2ad68400e3e7c40db18f/harness/baseline.py#L40-L49)卻一律一次讀完整題，差異可能混入解碼路徑的影響。未延後提問的 `recompute` 還會在[完整保留的快取](https://github.com/ilsao/EdgeAI-Hackathon/blob/11033b57f74cf15ef73c2ad68400e3e7c40db18f/harness/lib.py#L193-L203)後[追加](https://github.com/ilsao/EdgeAI-Hackathon/blob/11033b57f74cf15ef73c2ad68400e3e7c40db18f/harness/lib.py#L223-L226)末 token，若原末 token 可見就會重複。

**評分與測試。** [score.py](https://github.com/ilsao/EdgeAI-Hackathon/blob/11033b57f74cf15ef73c2ad68400e3e7c40db18f/harness/score.py#L54-L74)只取有壓縮和還原紀錄的題目。[exact 與 contains](https://github.com/ilsao/EdgeAI-Hackathon/blob/11033b57f74cf15ef73c2ad68400e3e7c40db18f/harness/score.py#L18-L44)會合併連續空白，英文 F1 將單獨的 A 當冠詞移除，連 A 對 A 都得零。[mixscore](https://github.com/ilsao/EdgeAI-Hackathon/blob/11033b57f74cf15ef73c2ad68400e3e7c40db18f/tools/mixscore.py#L25-L35)排除 BF16 總分低於 5 的任務後平均各任務比值。[checks](https://github.com/ilsao/EdgeAI-Hackathon/blob/11033b57f74cf15ef73c2ad68400e3e7c40db18f/harness/checks.py#L115-L131)僅抽最短和最長兩題，[往返測試](https://github.com/ilsao/EdgeAI-Hackathon/blob/11033b57f74cf15ef73c2ad68400e3e7c40db18f/tests/test_roundtrip.py#L1-L6)載入根目錄實作，[邊界測試](https://github.com/ilsao/EdgeAI-Hackathon/blob/11033b57f74cf15ef73c2ad68400e3e7c40db18f/tools/edge_check.py#L1-L7)檢查指定版本的執行與還原。通過檢查不能證明整套答題表現。

## 建議的配對比較

1. 固定來源版本、抽樣種子、題號、模板、切點、參考答案、生成上限與檔案雜湊。記錄實際壓縮長度並檢查範圍。拒收重複或缺題的結果。
2. 同題跑 BF16、v13_r180 與候選版。延後提問和完整提示分開報告，各自共用切點、解碼路徑和遮罩規則。另列原評測器的整題 BF16 對照，量化路徑差異。
3. 預先指定主評分規則，另列 contains 供比對。依總位元組比算壓縮率，以 `100 × 壓縮版總分 / BF16 總分` 算 Performance。二元指標列轉對、轉錯及答對保留率，按題型分層配對重抽樣，報候選版相對 v13 的差值與 95% 區間。獨立留出集用於驗證，另報本地 95 門檻的餘裕。
