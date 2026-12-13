# v13_r180 與新候選的評測可比性

**比較新候選時，應使用同批重測的 v13_r180，並把延後提問與完整提問分開。** 本地核對 [v13 程式與資產雜湊](pooled.py#L65-L75)。作者的原始抽樣清單未隨版本提供，本地沿用[英文模板](../v13/lbtemplates.py#L1-L24)，[按任務重抽](../v13/lbplan.py#L20-L84)，排除舊開發及驗證題號，每項最多十題。這能對照相同程式在本地的表現，無法重建[作者原題分布](../oj_proxy/dxnn1u.md#L18)。

## 問題何時可見

| 流程 | 作者版本 `11033b57` | 本次驗收 |
| --- | --- | --- |
| 延後提問 | [依完整分詞的字元位置切開](https://github.com/ilsao/EdgeAI-Hackathon/blob/11033b57f74cf15ef73c2ad68400e3e7c40db18f/harness/lib.py#L301-L340)，前段可含任務指令。還原後預設[逐 token 輸入後段](../v13/reference.py#L104-L110)，[BF16 一次讀完整題](https://github.com/ilsao/EdgeAI-Hackathon/blob/11033b57f74cf15ef73c2ad68400e3e7c40db18f/harness/baseline.py#L40-L49)。 | LongBench [僅讀前綴](teacher.py#L11-L16) 做 [prefill 及壓縮](formal.py#L93-L115)。`matched` BF16 與候選均自相同切點用[手寫 GQA 逐 token 輸入後段](formal.py#L119-L160)。另存的 `full` 只供[核對分母](pooled.py#L398-L401)。 |
| 完整提問 | 可直接採完整 prefill 的首個答案 token，或用 `recompute` [在原位置重播提示末 token](../v13/reference.py#L111-L115)。後者[保留原快取](../v13/reference.py#L44-L56)並[追加一格 KV](../v13/reference.py#L76-L82)，原末位置可見時會重複。 | [完整輸入先壓縮](prompt.py#L225-L231)。BF16、v13 與候選都[裁去最後一格 KV 及相應遮罩](prompt.py#L106-L119)，再於原位置重播一次，從各自的 logits 決定首個答案 token。[兩側共用同一解碼函式](prompt.py#L161-L186)。 |

首個 token 若直接沿用未壓縮預測，單 token 答案就無法檢驗還原後的首步決策。[三種首步協定](alternate.py#L29-L34)各有[自己的 BF16 分母](alternate.py#L300-L317)，早期只診斷前 16／32 步。後續[同封包核對](results/compatibility/report.md)保留 156 題英文 LongBench 與 600 題短答的原始上限。此項診斷用記憶體內的序列化物件，在同一程序中以不同解碼實例執行，裁切與重複兩組會額外收集生成 token 和比對文字。時間與獨立程序的主驗收分開看。新候選的[完整聊天探測分支](extended_build.py#L25-L49)依賴可見的聊天結尾。切換提問時機會同時改變可用資訊、壓縮分支與封包大小，兩組差值無法單獨歸因於量化或淘汰。

## 分數與外推界線

- **延後提問**合計[英文 LongBench 156 題](pooled.py#L42-L56)、[QuALITY 340 題及 RULER 128 題](pooled.py#L375-L382)。後兩組的 BF16 與候選都[分塊輸入後段](regress.py#L163-L200)，[每塊至多 128 tokens](../distill/continuation.py#L42-L59)。三組依序採[各任務原評分](../v13/lbmetrics.py#L74-L101)、[單一正確選項字母及 RULER 任務評分](regress.py#L252-L261)。QuALITY 四題共用一份封包，624 題共計 369 份，壓縮率按[原始與序列化總位元組之比](pooled.py#L245-L261)計算。
- **分母效應**可用 `差距（百分點）= 100 ×（候選總分 − v13 總分）／ matched BF16 總分` 判讀。[固定題目與候選得分](pooled.py#L249-L274)時，更換共同的正分母會影響差距大小及 95% 判定，無法翻轉版本排名。若排名顛倒，應查題目組成、評分權重或實際生成的回答。作者另有[排除低分母任務後平均各任務比值](https://github.com/ilsao/EdgeAI-Hackathon/blob/11033b57f74cf15ef73c2ad68400e3e7c40db18f/tools/mixscore.py#L25-L35)的算法，兩種分數不可互換。
- **可採信的結論**限於固定題組、相同提問協定及[分程序驗收](host.py#L66-L72)下的相對表現與封包成本。[按文章配對重抽](pooled.py#L205-L241)能反映這批題目的抽樣波動，無法消除反覆選型偏差。v13 曾通過官方驗收，也無法據此推定新候選的官方通過率、排名或 [RTX 5090 的 60 秒餘裕](pooled.py#L354-L360)。
