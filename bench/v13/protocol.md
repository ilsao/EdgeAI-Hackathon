# v13_r180 配對驗證

## 程式來源

取自 [exp/dxnn1u 的 v13_r180](https://github.com/ilsao/EdgeAI-Hackathon/tree/11033b57f74cf15ef73c2ad68400e3e7c40db18f/submissions/v13_r180)。本地 [原版](../../highrate/submissions/v13_r180/)同時核對了 [SHA-256](v13_r180.json) 與 Git blob ID。資產與本地 fit176 完全相同，直接複製相同位元組。新版各自使用自己目錄中的兩個檔案。

- **v13_r180** 保留原始程式和資產。作者的 [v12](https://github.com/ilsao/EdgeAI-Hackathon/blob/11033b57f74cf15ef73c2ad68400e3e7c40db18f/submissions/v12_f176vf100/README.md) 已將 INT4 列預算改為每 token 96 bytes，數字和大寫字詞的優先度乘二，未保留殘差的 V 採用完整共享預測。[v13](https://github.com/ilsao/EdgeAI-Hackathon/blob/11033b57f74cf15ef73c2ad68400e3e7c40db18f/submissions/v13_r180/compress.py#L366-L423) 只增加殘差列可用的位元組，將一般和緊縮預算除數各減 40。
- **[v13_exact](build_exact.py)** 保留原選位、量化、偏移修正，以及哪一筆必須用較小預算重編的判定。等原版封包完成後，解開原有欄位，以 spectrum197 的可逆編碼重新封裝。以熵編碼處理 PQ 索引與增益，以頭尾預測殘差、遮罩分布和共享碼的相鄰資訊壓低位元組數。同一封包若沒有變小便沿用原版格式。額外固定參數來自已有通用編碼表。建置前逐一比對原版資產的張量描述與儲存區，新增的三個欄位為 center、predictor、freq。移除逐題輸入在物件上的暫存，改用函式參數。
- **[v13_joint](build_joint.py)** 以 v13_exact 為起點。只在原模型的提問就緒程度低於門檻時，將可變位元組預算設為 93%。每個 head-position 可略去殘差（額外成本零）、使用 PQ（估計 15 bytes），或改用原始 K/V 的分組 INT4（148 bytes）。對高重要度候選預估三種誤差，計入缺省 K 使用 70% 共享預測的影響。將誤差改善量除以額外成本。如果從 PQ 升到 INT4 的邊際收益更高，合併成直接選 INT4 的決策。其餘候選仍可用廉價 PQ。依全域預算取捨，高精度列數可隨文章改變。數字與大寫權重同時用於 INT4 及 PQ。所有位置的共享預測仍可見，淘汰的是每個 head 的額外細節。試估不含最後的通道校正。實際壓縮比一律由最終封包量得。

## 評測路徑

[來源查核](../oj_proxy/dxnn1u.md)列出對方公開的評測方法與未提供的資料。使用[已凍結的代理清單](../oj_proxy/results/manifest.json)，保留 200 題開發及 600 題獨立複驗。最後 200 題未跑。新一輪以延後提問為主，依相同的文章和切點，與先前五版共用題目 ID。預先固定三個版本，沒有依開發分數調參再測複驗集。

1. [推論](paired.py)只將文章前綴交給壓縮器。各版獨立呼叫 `compress`，記錄 GPU 同步時間與實際序列化大小。另一個程序重新載入模型和解壓縮器。解壓縮器本身沒有取得模型。第三個程序才讀參考答案。計分前會檢查題目、程式、資產雜湊、資料完整性、權重版本和殘留 hook。
2. 主路徑同時對 BF16 與各版使用同一個延後提問流程。沿用 SDPA、原始位置、greedy 及 `enable_thinking=False`。主指標為忽略大小寫的 EM，另列 contains、正規化 EM、token F1 及原始回答一致率。各指標的 Performance 都用壓縮總分除以同一流程的 BF16 總分，保留率只看 BF16 的滿分題。詳見[評分定義](../oj_proxy/protocol.md)。
3. **解碼相容性**只在 200 題開發集額外量測。沿用對方 [lib.py](https://github.com/ilsao/EdgeAI-Hackathon/blob/11033b57f74cf15ef73c2ad68400e3e7c40db18f/harness/lib.py#L173-L290) 的手寫 GQA 和 [score.py](https://github.com/ilsao/EdgeAI-Hackathon/blob/11033b57f74cf15ef73c2ad68400e3e7c40db18f/harness/score.py#L18-L44) 的字串與 F1 計分，程式見 [reference.py](reference.py)。同一批壓縮回答分別與完整 prefill BF16、逐 token 補問題的 BF16 比較。兩個分母下的壓縮分數相同，但 Performance、轉錯題數和保留率都可能改變。資料來源、指令位置和答案長度依本地代理，不能當成作者原始資料的重跑。
4. **可逆性**另行還原 v13_r180 和 v13_exact，逐位元比對全部 36 層、所有 head 的 K、V 與 mask，包含正負零的差異，並比較實際產生的完整回答。這項核對不計入單題時間。相同還原結果可以支持改用可逆封裝，但不能證明任意硬體或未知輸入一定相同。
5. **Teacher forcing** 固定 BF16 greedy 生成的 token 歷史，含停止 token。以相同 suffix 和歷史對兩邊重新計算 logits，逐 token 量測首選 token 一致率、KL(BF16 ‖ 壓縮版) 和 BF16 實際生成 token 的 NLL 增量，總和除以有效 token 數。此處評估的是分布穩定性，評分器未把參考答案送進壓縮器。原作者沒有提供 tfkl 執行程式，這是本地定義。
6. [彙整](summarize.py)對 16 個分片的來源和完整配對做檢查，依題型和長度分層，以題目 ID 為抽樣單位做 5,000 次配對 bootstrap。成本表包含同一筆 prefill、個別壓縮、存取、還原及解碼。額外診斷不計入耗時。[壓測](stress.py)另以單一版本和兩個程序核對 4,096、8,193 和 16,384 tokens 的資料，包括隨機 ID、長表格、完整與延後提問。H200 的 PyTorch 配置上限設為 30 GiB，無法替代 RTX 5090 實機量測。

## 英文 LongBench 補充對照

[抽樣器](lbplan.py)使用 [exp/dxnn1u 公開的 lbfull 模板與長度](https://github.com/ilsao/EdgeAI-Hackathon/blob/11033b57f74cf15ef73c2ad68400e3e7c40db18f/data/build_eval.py) 和 LongBench-v1 英文原始 JSONL。每任務各以固定種子打散，最多選 10 題。排除固定開發 240 及驗證 640 題的 ID，並在本批內去除相同文章。作者的 dev3 清單未附，無法保證排除作者曾看過的題目或其他舊實驗的材料。為遵守本專案範圍，前綴至少 4,096 tokens，完整 prompt 至多 16,000 tokens。

[測試](lb_run.py)依完整分詞後的 offset，在模板的 context 結束處切分。指令若在文件之前，壓縮器會看到該段指令。依對方的 prefill hook 讀取最後 32 個 query，以 `torch.save` 寫入 BytesIO 計算大小，按任務生成上限用手寫 GQA 解碼。主要對照沿用 `--defer-question` 的完整 prefill BF16 分母，再報兩邊皆延後提問的分母。兩個分母共享相同的壓縮結果。原始碼出處見 [lbtemplates.py](lbtemplates.py) 和 [lbmetrics.py](lbmetrics.py)。

[彙整](lbsummary.py)保留作者的任務別計分，同時列英文 F1、完整比對、字串包含、回答一致率及流失題數。程式碼以 difflib 計算相似度，摘要採空白分詞的 LCS F1，與舊回歸使用的 LongBench 原始實作有差異。以任務分層進行 5,000 次配對重抽。這份報表用於比較評測流程，沒有併入 600 題複驗。
