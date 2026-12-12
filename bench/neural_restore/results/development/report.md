# development

98 matched LongBench-v1 cases. Context range 4195–15921. Stratified paired bootstrap, 10,000 draws.

| Arm | Aggregate ratio | Performance | Δ to plus3_fast [95% CI], pp | Retrieval | H200 seconds mean / P95 / max | GPU peak GiB | >60s |
|---|---:|---:|---:|---:|---:|---:|---:|
| plus3_fast | 31.46× | 107.16% | +0.00 [0.0, 0.0] | 9.0/9 | 12.20 / 34.28 / 54.26 | 20.32 | 0 |
| k10-b3-r0 | 46.52× | 88.40% | -18.75 [-30.85, -7.21] | 7.0/9 | 11.22 / 31.93 / 39.79 | 20.32 | 0 |
| k10-b3-r16 | 45.46× | 106.43% | -0.73 [-9.94, 8.49] | 8.0/9 | 12.00 / 32.55 / 49.07 | 20.32 | 0 |
| k10-b3-r4 | 46.49× | 106.37% | -0.79 [-9.95, 8.4] | 8.0/9 | 8.44 / 18.95 / 38.12 | 20.32 | 0 |

Compression–Performance Pareto frontier: plus3_fast, k10-b3-r0, k10-b3-r16, k10-b3-r4
