# Bilingual retrieval-head calibration

Changed 34 of 144 head selections across 23 of 36 layers. Both arms use identical per-layer token budgets, INT4 grouping and prompt prefills.

The rerun reproduced 53/100 original INT4 predictions.

| Task | N | English Performance | Bilingual Performance | Change | Ratio |
|---|---:|---:|---:|---:|---:|
| All | 100 | 91.01 | 90.72 | -0.29 | 67.69× |
| 2wikimqa | 5 | 100.00 | 100.00 | +0.00 | 67.96× |
| dureader | 5 | 81.15 | 92.76 | +11.61 | 67.26× |
| gov_report | 5 | 81.57 | 77.70 | -3.87 | 67.99× |
| hotpotqa | 4 | 100.00 | 100.00 | +0.00 | 68.06× |
| lcc | 4 | nan | nan | +nan | 67.57× |
| lsht | 5 | 100.00 | 100.00 | +0.00 | 68.13× |
| multi_news | 4 | 83.60 | 85.73 | +2.14 | 68.00× |
| multifieldqa_en | 4 | 82.22 | 80.01 | -2.21 | 67.28× |
| multifieldqa_zh | 5 | 52.50 | 49.39 | -3.11 | 67.00× |
| musique | 5 | 122.73 | 122.73 | +0.00 | 67.80× |
| narrativeqa | 5 | 115.35 | 81.59 | -33.76 | 68.49× |
| passage_count | 5 | nan | nan | +nan | 68.11× |
| passage_retrieval_en | 5 | 100.00 | 100.00 | +0.00 | 68.37× |
| passage_retrieval_zh | 5 | 80.00 | 80.00 | +0.00 | 64.21× |
| qasper | 5 | 97.04 | 96.74 | -0.30 | 67.44× |
| qmsum | 5 | 94.18 | 102.17 | +7.99 | 67.62× |
| repobench-p | 4 | 94.74 | 0.00 | -94.74 | 67.77× |
| samsum | 5 | 81.61 | 86.40 | +4.78 | 67.45× |
| trec | 5 | nan | nan | +nan | 66.76× |
| triviaqa | 5 | 100.00 | 100.00 | +0.00 | 67.60× |
| vcsum | 5 | 90.52 | 109.11 | +18.58 | 67.85× |

Longest bilingual H200 sample: 9.95 s. Samples above 60 s: 0.
The two archive names differ in length. Reported ratios use measured on-disk sizes including ZIP entry names.
This local harness uses the first greedy token from full prefill for both arms.
