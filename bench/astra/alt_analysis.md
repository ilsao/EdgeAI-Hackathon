# 完整提問時，解碼流程會改變各版 Performance 的高低順序

本頁保留開發階段的 60 題診斷。凍結後的 156 題與短答 600 題結果見[完整首步比較](results/compatibility/report.md)。

在這 60 題上，裁掉末列再重播時，兩個候選的 LongBench Performance 都略高於 `v13_r180`。改用完整 prefill 的首個預測後，兩者都低於 `v13_r180`。**即使首個 token 必定相同，後續回答仍可能分歧。**

## 三種解碼流程

[prompt.py](prompt.py) 在壓縮前已讀入完整問題，分開執行編碼、解碼及評分。BF16 與候選都採 `replay`，先移除最後一列 K、V 與遮罩，再於原位置重播最後一個輸入 token，以各自的 logits 決定回答首個 token。

[alternate.py](alternate.py) 在同一程序內以獨立解碼器還原，每題每版只壓縮一次。另測兩種保留末列的流程。`prefill` 直接沿用完整 BF16 prefill 的首個預測，首步一致由流程保證。`duplicate` 在原位置再送入末 token，讓快取多出一列。後續生成可見的 KV 也可能不同，因此無法把差異全歸於首個 token。

## 同題比較

取原 156 題英文 LongBench 中生成上限為 32 的六個任務，各 10 題。每列都和同一流程的 BF16 比較。首步及前 16、32 步全同欄是題數，包含提前結束的 EOS。首步後一致率按 token 加總，較短回答缺少的位置算不一致。

| 流程 | 版本 | 首步相同 | 前 16 步全同 | 前 32 步全同 | 首步後一致率 | LongBench Performance |
|---|---|---|---|---|---|---|
| replay | v13_r180 | 57 | 49 | 48 | 61.61% | 99.06% |
| replay | asp_sail | 58 | 54 | 53 | 69.26% | 100.02% |
| replay | asp_stretch | 59 | 57 | 54 | 78.04% | 100.02% |
| prefill | v13_r180 | 60 | 51 | 48 | 74.59% | 99.05% |
| prefill | asp_sail | 60 | 52 | 50 | 64.35% | 96.79% |
| prefill | asp_stretch | 60 | 51 | 48 | 63.64% | 96.79% |
| duplicate | v13_r180 | 57 | 50 | 48 | 74.51% | 96.70% |
| duplicate | asp_sail | 57 | 52 | 50 | 66.43% | 96.82% |
| duplicate | asp_stretch | 56 | 50 | 49 | 63.77% | 96.82% |

BF16 本身也會變。相對於 `replay`，`prefill` 有 3 題首步改變、5 題序列改變，`duplicate` 分別有 6 題與 8 題。三種流程的 BF16 LongBench 總分依序為 31.256、31.056、31.256，精確命中數則為 24、23、26。

## 分支差異

兩個候選的 `merged` 與 `joint` 在 `replay` 都有 50/50 題序列全同。改用 `prefill` 後分別為 36/38 與 11/12，`duplicate` 為 37/38 與 11/12。尤其 `merged` 在 `duplicate` 仍有 164/165 個 token 相同，LongBench 總分卻比同流程 BF16 少了整整 1 分。

`asp_sail` 其餘 9 題走 `extended`、1 題走 `dense`，`asp_stretch` 其餘 10 題全走 `extended`。兩組在 `replay` 只有 3/10 與 4/10 題序列全同，但各自的 BF16 總分僅約 0.14，整體 Performance 很難反映這些差異。分支由壓縮器選擇，各組題目難度也可能不同。

資料僅取自 `$KV_WORK/astra-v1/results/altproof/summary.json`。這是本地完整提問的短答診斷，無法據此判定官方採用的流程或估計延後提問的表現。
