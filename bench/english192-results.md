# Matched 192-passage calibration comparison

The second batch uses the same seed, record numbers, evidence positions and distractor choices in English and Chinese. All arms use four heads per layer, 5% token retention and INT4.

| Arm | Calibration | Performance | Compression | Max H200 seconds |
|---|---|---:|---:|---:|
| B | 96 English (historical) | 88.18 | 67.70× | 10.32 |
| D | 96 English + 96 Chinese (paired rerun) | 92.96 | 67.70× | 10.49 |
| E | 192 English (paired rerun) | 88.08 | 67.70× | 10.28 |

E − D: -4.89 Performance points; task-stratified paired bootstrap 95% interval [-11.20, +1.08] (10,000 resamples).
D and E selected 111/144 of the same layer/head pairs. The D rerun exactly reproduced 100/100 historical D predictions.
All runs use the same full-KV denominator and first-token-from-prefill protocol. H200 timing excludes model loading.
