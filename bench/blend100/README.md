# 以較高精度保存 KV 的配對版本

本目錄為 [blend](../blend/README.md) 的配對測試。封裝在 [highrate/submissions/blend100](../../highrate/submissions/blend100)，只包含 `compress.py` 和 `assets.pt`。與主候選相比，預算參數由 171 降到 101，可以為更多 head 和位置傳送殘差。固定資產完全相同。此版本檢查超過 100× 的原始目標，無法以這個壓縮率超越 173.43×。

[封裝雜湊](freeze.json) · [三種長度測試](results/stress.json) · [驗證原則](../blend/protocol.md) · [作業紀錄](../blend/jobs.md)

