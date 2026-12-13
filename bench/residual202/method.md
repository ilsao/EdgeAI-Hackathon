# 稀疏殘差編碼與開發測試

[事前方案](protocol.md)將新增位元集中在重播時重要、殘差相對大的列。[實驗實作](displace.py)先取得 refine198 的重建，使用 [tangent199 的無損打包](../tangent199/compact.py)減少序列化對齊成本，再對選中的列存量化殘差和位置差分。每件實際序列化後檢查大小。壓縮器不會看到延後提問的問題或答案。

在 [64 個開發前綴](results/projection.json)的第一組 32 篇上，Value 補充讓首 token 分布對 BF16 的平均 KL 從 0.4723 降至 0.4255。在第二組 32 篇上則從 0.5358 升至 0.5509。兩組注意力輸出平方誤差都變小。這顯示只看重建誤差容易誤判生成品質。

| 候選 | RACE 答對 / 1200 | RACE 平均 KL | LongBench dev Performance | QuALITY 嚴格 / 1120 | 限制四選一 | 開頭字母 |
|---|---:|---:|---:|---:|---:|---:|
| refine198 | 961 | 0.6683 | 100.890% | 356 | 761 | 754 |
| light | 956 | 0.6507 | 98.096% | 358 | 765 | 759 |
| value | 958 | 0.6263 | 97.618% | 356 | 766 | 759 |
| dual | 957 | 0.6323 | 98.728% | 353 | 763 | 756 |
| binary | 960 | 0.6032 | 98.834% | 359 | 767 | 760 |

[RACE 和 LongBench](results/blocks.json)使用 480 篇前綴。[QuALITY train](results/novels.json)的 112 篇各問十題，兩種提示格式各 560 題，限制四選一和開頭字母用於診斷輸出格式。四個候選的 RACE KL 都下降，卻都少答對 1 至 5 題。LongBench 也都下降超過 2 個百分點。

[開發篩選](selection.json)沒有合格候選。依事前指定的回歸試驗，保留 value 做一次固定驗證。它在 QuALITY train 的兩個輔助判讀方式各多對五題，嚴格評分持平。沒有用驗證結果替換候選。

## 獨立性與合規檢查

- [完整提問測試](../timing/README.md)兩種批次重播方式都降低 240 題開發分數。保留原版處理方式，只有封包打包不同。
- [跨程序測試](results/residual202-verify.json)涵蓋 7 個 4,096 至 16,384 token 案例。還原端不提供模型。另對[六件開發樣本](results/parity.json)比較提交檔與研究實作，還原的 Key、Value、遮罩逐元素相同。
- [封存清單](locked.json)包含 [compress.py](../../highrate/submissions/residual202/compress.py) 與 [assets.pt](../../highrate/submissions/residual202/assets.pt) 的 SHA-256、選擇設定、測試和排程程式。這些檔案在固定驗證前封存。沒有傳送至 OJ。
- 同一批驗證集已多次用於比較彙總分數，選型偏差仍然存在。時間和品質都無法保證會在官方環境重現。
