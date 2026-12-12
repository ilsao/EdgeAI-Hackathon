# route175 本地驗收

版本在驗收前[封存](locked.json)。見[方法](method.md)、[開發及驗收條件](protocol.md)和[雙程序檢查](results/route175-verify.json)。提交格式為 [compress.py](../../highrate/submissions/route175/compress.py) 和 [assets.pt](../../highrate/submissions/route175/assets.pt)。此版在延後提問的主要驗收上未達標。

| 固定資料與提問時機 | 題數 | 壓縮分 / BF16 分 | Performance | 序列化壓縮率 |
|---|---:|---:|---:|---:|
| QuALITY 延後提問 | 340 | 224 / 239 | 93.72% | 176.32× |
| QuALITY 完整提問 | 340 | 237 / 240 | 98.75% | 176.21× |
| RULER 延後提問 | 128 | 112.93 / 115.13 | 98.09% | 176.65× |
| LongBench 延後提問 | 640 | 346.95 / 362.11 | 95.82% | 176.42× |
| LongBench 完整提問 | 640 | 354.95 / 362.44 | 97.93% | 176.27× |

兩種提問時機在同一組 [QuALITY](https://huggingface.co/datasets/tasksource/QuALITY) 85 篇文章上各回答相同的 340 道題。延後提問每篇先壓一次，再分開回答四個問題。完整提問每題先把問題加入提示，壓縮後以最後一個 token 重播啟動解碼。嚴格比對單一選項。原始正確率分別為 65.88% 與 69.71%，BF16 為 70.29% 與 70.59%。按文章重抽的相對分數 95% 區間分別為 89.03–98.40%、95.58–101.92%。不合併兩種模式判定過關。

[QuALITY 和 RULER 報告](results/1021964.json)使用[原驗證清單](../fresh174/results/plan.json)。[RULER](https://huggingface.co/datasets/simonjegou/ruler) 和 [LongBench](results/1021968.json) 作為回歸測試。[獨立核對](results/audit.json)檢查檔案雜湊、長度、封包大小與分母。這組驗證題在先前版本也做過驗收，無法當作完全未見的測試集。時限只在 H200 本機環境測量。沒有送交 OJ。

