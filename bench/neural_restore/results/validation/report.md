# validation

200 matched LongBench-v1 cases. Context range 4191–16257. Stratified paired bootstrap, 10,000 draws.

| Arm | Aggregate ratio | Performance | Δ to plus3_fast [95% CI], pp | Retrieval | H200 seconds mean / P95 / max | GPU peak GiB | >60s |
|---|---:|---:|---:|---:|---:|---:|---:|
| plus3_fast | 31.38× | 94.81% | +0.00 [0.0, 0.0] | 20.0/20 | 11.07 / 33.21 / 59.13 | 20.44 | 0 |
| k10-b3-r0 | 46.36× | 86.90% | -7.91 [-17.08, 1.31] | 15.0/20 | 10.13 / 30.66 / 52.02 | 20.44 | 0 |
| k10-b3-r16 | 45.25× | 90.57% | -4.24 [-12.38, 3.96] | 16.0/20 | 10.52 / 31.16 / 52.14 | 20.44 | 0 |
| k10-b3-r4 | 46.33× | 89.66% | -5.14 [-13.77, 3.35] | 16.0/20 | 10.52 / 31.22 / 52.14 | 20.44 | 0 |

Compression–Performance Pareto frontier: plus3_fast, k10-b3-r0, k10-b3-r16, k10-b3-r4
