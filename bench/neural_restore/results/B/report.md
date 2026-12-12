# B

100 matched LongBench-v1 cases. Context range 4203–16146. Stratified paired bootstrap, 10,000 draws.

| Arm | Aggregate ratio | Performance | Δ to plus3_fast [95% CI], pp | Retrieval | H200 seconds mean / P95 / max | GPU peak GiB | >60s |
|---|---:|---:|---:|---:|---:|---:|---:|
| plus3_fast | 31.38× | 95.08% | +0.00 [0.0, 0.0] | 10.0/10 | 12.51 / 33.22 / 59.13 | 20.42 | 0 |
| k10-b3-r0 | 46.36× | 79.90% | -15.18 [-27.98, -2.1] | 6.0/10 | 11.53 / 30.69 / 52.02 | 20.42 | 0 |
| k10-b3-r16 | 45.25× | 87.32% | -7.76 [-20.49, 5.16] | 7.0/10 | 12.07 / 31.19 / 52.14 | 20.42 | 0 |
| k10-b3-r4 | 46.33× | 89.14% | -5.95 [-20.41, 8.4] | 7.0/10 | 12.05 / 31.25 / 52.14 | 20.42 | 0 |

Compression–Performance Pareto frontier: plus3_fast, k10-b3-r0, k10-b3-r4
