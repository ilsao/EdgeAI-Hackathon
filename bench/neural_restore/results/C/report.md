# C

100 matched LongBench-v1 cases. Context range 4191–16257. Stratified paired bootstrap, 10,000 draws.

| Arm | Aggregate ratio | Performance | Δ to plus3_fast [95% CI], pp | Retrieval | H200 seconds mean / P95 / max | GPU peak GiB | >60s |
|---|---:|---:|---:|---:|---:|---:|---:|
| plus3_fast | 31.37× | 94.53% | +0.00 [0.0, 0.0] | 10.0/10 | 9.62 / 27.53 / 41.92 | 20.44 | 0 |
| k10-b3-r0 | 46.36× | 94.06% | -0.46 [-11.57, 11.19] | 9.0/10 | 8.74 / 24.79 / 41.85 | 20.44 | 0 |
| k10-b3-r16 | 45.25× | 93.89% | -0.64 [-8.88, 8.62] | 9.0/10 | 8.97 / 24.88 / 42.26 | 20.44 | 0 |
| k10-b3-r4 | 46.33× | 90.21% | -4.32 [-11.52, 3.4] | 9.0/10 | 8.99 / 24.88 / 42.19 | 20.44 | 0 |

Compression–Performance Pareto frontier: plus3_fast, k10-b3-r0
