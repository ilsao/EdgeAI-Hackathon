# Calibration size and diversity

All arms use Qwen3-8B, 5% token retention, four retrieval heads per layer and the same 4-bit codec and layer budgets. Performance uses the same full-KV score denominator for all arms. A reuses the existing English control from job 1005796.

| Arm | Calibration | Compression | Performance | Δ vs A | Max H200 s | Half-set overlap |
|---|---|---:|---:|---:|---:|---:|
| A | 24 English, direct lookup (existing paired control) | 67.70× | 91.01 | +0.00 | 10.52 | — |
| B | 96 English, direct lookup, including A's 24 passages | 67.70× | 88.18 | -2.83 | 10.32 | 138/144 |
| C | 96 English, 24 each: direct lookup, same-name distractor, paraphrase, two evidence spans | 67.70× | 90.59 | -0.41 | 10.16 | 134/144 |
| D | All 96 English passages from B plus 96 Chinese direct lookups | 67.70× | 92.96 | +1.96 | 10.12 | 135/144 |

B − A: -2.83. C − B: +2.41. D − B: +4.78.

D changes both language mix and sample count. Half-set overlap counts matching selected heads in disjoint, balanced halves of each calibration set.

| Task | N | A | B | C | D |
|---|---:|---:|---:|---:|---:|
| 2wikimqa | 5 | 100.00 | 100.00 | 100.00 | 100.00 |
| dureader | 5 | 81.15 | 85.80 | 78.98 | 81.84 |
| gov_report | 5 | 81.57 | 75.12 | 78.61 | 74.80 |
| hotpotqa | 4 | 100.00 | 100.00 | 100.00 | 100.00 |
| lcc | 4 | — | — | — | — |
| lsht | 5 | 100.00 | 0.00 | 0.00 | 200.00 |
| multi_news | 4 | 83.60 | 91.61 | 89.17 | 88.15 |
| multifieldqa_en | 4 | 82.22 | 82.22 | 93.14 | 78.58 |
| multifieldqa_zh | 5 | 52.50 | 52.50 | 87.15 | 49.39 |
| musique | 5 | 122.73 | 122.73 | 122.73 | 122.73 |
| narrativeqa | 5 | 115.35 | 115.35 | 115.35 | 108.24 |
| passage_count | 5 | — | — | — | — |
| passage_retrieval_en | 5 | 100.00 | 100.00 | 100.00 | 100.00 |
| passage_retrieval_zh | 5 | 80.00 | 80.00 | 80.00 | 80.00 |
| qasper | 5 | 97.04 | 103.44 | 103.10 | 100.53 |
| qmsum | 5 | 94.18 | 93.18 | 90.86 | 97.03 |
| repobench-p | 4 | 94.74 | 94.74 | 0.00 | 0.00 |
| samsum | 5 | 81.61 | 81.61 | 87.93 | 82.86 |
| trec | 5 | — | — | — | — |
| triviaqa | 5 | 100.00 | 100.00 | 100.00 | 100.00 |
| vcsum | 5 | 90.52 | 96.55 | 98.80 | 100.93 |

D − B paired bootstrap 95% interval: [-1.15, +11.18] Performance points (10,000 resamples stratified by task).

Historical A and the new runs agreed on 100/100 prefill first tokens. B, C and D share the same prefill on each example. No held-out leaderboard score is implied.
