# Kitty and MixKVQ with the frozen D selector

P50 uses the historical packed run. Six new arms retain the same 5% of positions per head, use 32 queries, eight bf16 tail positions, 64-position key pages, 64-channel value groups and level-1 DEFLATE. Channel indices, partial-page padding, affine parameters and outer torch.save overhead are counted.

| Arm | Score rule | K channels BF16 / INT4 / INT2 | V bits | Calibration bytes Δ | Eval bytes | Eval bytes Δ | Ratio | Performance | Δ vs P50 [95% paired interval] | Max H200 s | >60 s |
|---|---|---|---:|---:|---:|---:|---:|---:|---|---:|---:|
| P50 | uniform | 0/128/0 | 4 | — | 1,951,498,580 | +0.00% | 74.49× | 94.60 | +0.00 [+0.00, +0.00] | 11.23 | 0 |
| KIT | kitty | 0/16/112 | 2 | — | 1,141,731,156 | -41.49% | 127.33× | 95.02 | +0.43 [-1.87, +2.73] | 10.60 | 0 |
| MIX | mix | 6/38/84 | 2 | — | 1,331,460,052 | -31.77% | 109.18× | 95.90 | +1.30 [-0.88, +3.80] | 10.16 | 0 |
| HYB | mix | 0/16/112 | 2 | — | 1,142,555,604 | -41.45% | 127.24× | 94.86 | +0.26 [-1.20, +1.78] | 10.59 | 0 |
| KMT | kitty | 0/104/24 | 4 | -0.27% | 1,944,012,244 | -0.38% | 74.78× | 91.56 | -3.03 [-8.98, +0.19] | 10.81 | 0 |
| MMT | mix | 2/96/30 | 4 | +0.03% | 1,949,533,332 | -0.10% | 74.57× | 91.26 | -3.34 [-9.31, +0.15] | 10.83 | 0 |
| HMT | mix | 0/104/24 | 4 | -0.26% | 1,944,184,596 | -0.37% | 74.77× | 92.00 | -2.60 [-8.52, +0.69] | 10.86 | 0 |

HYB − KIT (score rule only): -0.17 [-2.45, +2.09].

HMT − KMT (score rule only): +0.44 [-0.26, +1.11].

Prefill first-token agreement with historical P50: 100/100. Bootstrap: 10,000 within-task paired resamples. Task scores below use the full-KV denominator; a dash indicates a zero denominator.

| Task | N | P50 | KIT | MIX | HYB | KMT | MMT | HMT |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 2wikimqa | 5 | 66.67 | 66.67 | 88.89 | 66.67 | 66.67 | 66.67 | 66.67 |
| dureader | 5 | 91.74 | 93.91 | 90.11 | 86.36 | 93.24 | 89.65 | 92.29 |
| gov_report | 5 | 67.02 | 71.94 | 71.33 | 67.04 | 71.81 | 71.48 | 70.96 |
| hotpotqa | 4 | 100.00 | 100.00 | 100.00 | 100.00 | 100.00 | 100.00 | 100.00 |
| lcc | 4 | — | — | — | — | — | — | — |
| lsht | 5 | 100.00 | 100.00 | 100.00 | 100.00 | 0.00 | 0.00 | 0.00 |
| multi_news | 4 | 93.32 | 85.89 | 90.92 | 91.28 | 92.17 | 87.13 | 94.29 |
| multifieldqa_en | 4 | 90.69 | 70.03 | 80.50 | 78.23 | 90.69 | 84.64 | 90.69 |
| multifieldqa_zh | 5 | 84.36 | 92.85 | 84.25 | 84.25 | 84.14 | 84.25 | 84.14 |
| musique | 5 | 114.55 | 122.73 | 122.73 | 114.55 | 114.55 | 114.55 | 114.55 |
| narrativeqa | 5 | 102.48 | 81.59 | 75.16 | 81.59 | 102.48 | 102.48 | 102.48 |
| passage_count | 5 | — | — | — | — | — | — | — |
| passage_retrieval_en | 5 | 100.00 | 100.00 | 100.00 | 100.00 | 100.00 | 100.00 | 100.00 |
| passage_retrieval_zh | 5 | 100.00 | 100.00 | 100.00 | 100.00 | 100.00 | 100.00 | 100.00 |
| qasper | 5 | 96.74 | 100.70 | 98.27 | 103.86 | 96.74 | 96.74 | 96.74 |
| qmsum | 5 | 103.18 | 90.36 | 100.77 | 101.53 | 103.39 | 100.49 | 101.19 |
| repobench-p | 4 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 |
| samsum | 5 | 96.93 | 111.78 | 113.19 | 115.79 | 92.46 | 94.14 | 96.93 |
| trec | 5 | — | — | — | — | — | — | — |
| triviaqa | 5 | 100.00 | 100.00 | 100.00 | 100.00 | 100.00 | 100.00 | 100.00 |
| vcsum | 5 | 90.43 | 100.43 | 88.58 | 95.77 | 79.20 | 96.97 | 96.13 |
