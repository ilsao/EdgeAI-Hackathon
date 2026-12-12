# development_extension

74 matched LongBench-v1 cases. Context range 4195–15824. Stratified paired bootstrap, 10,000 draws.

| Arm | Aggregate ratio | Performance | Δ to plus3_fast [95% CI], pp | Retrieval | H200 seconds mean / P95 / max | GPU peak GiB | >60s |
|---|---:|---:|---:|---:|---:|---:|---:|
| plus3_fast | 31.44× | 109.40% | +0.00 [0.0, 0.0] | 5.0/5 | 12.60 / 34.34 / 54.26 | 20.31 | 0 |
| k10-b3-r0 | 46.48× | 85.25% | -24.15 [-38.02, -10.75] | 4.0/5 | 11.56 / 33.92 / 39.79 | 20.31 | 0 |
| k10-b3-r16 | 45.40× | 105.66% | -3.74 [-14.34, 7.32] | 4.0/5 | 12.44 / 37.04 / 49.07 | 20.31 | 0 |
| k10-b3-r4 | 46.45× | 104.75% | -4.65 [-15.28, 6.54] | 4.0/5 | 8.59 / 19.10 / 38.12 | 20.31 | 0 |

Compression–Performance Pareto frontier: plus3_fast, k10-b3-r0, k10-b3-r16, k10-b3-r4
