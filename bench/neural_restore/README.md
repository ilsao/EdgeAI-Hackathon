# Neural assistance for plus3_fast

This study uses a frozen KVzip+ adapter for Qwen3-8B and strictly separates article encoding from greedy answering. Diagnostic code and results live here; portable research packages and intermediate runs use `$KV_WORK/neural_restore`. The previous DCKV study and the conservative submission are independent.

## Sources and constraints

- [Original paper](https://arxiv.org/abs/2608.01247), [author project](https://paper.pnu-cvsp.com/RestoreKV/), [author inference and training](https://github.com/cvsp-lab/RestoreKV/tree/2dbcfa9bf6573014237baa5887cda9eff87653f2), [checkpoint and license](https://huggingface.co/higokri/RestoreKV/tree/dbe67ced867b36af1254f75737728f648fe98fed), [KVPress integration](https://github.com/NVIDIA/kvpress/blob/0c911702741198df6f5120efe9b4302b6969d849/kvpress/presses/restorekv_press.py).
- The 43,881,281-byte checkpoint contains 8 BF16 embeddings and 504 rank-8 LoRA tensors. The model card states CC BY-NC 4.0; the authors' repository code is MIT, the NVIDIA diagnostic scoring code Apache-2.0. Attribution belongs to Changwoo Baek, Seungjun Shin and Kyeongbo Kong. The checkpoint metadata identifies step 5000, KVzip+ pair scoring and a teacher-response mixture. We repackage exactly the embeddings and A/B parameters. Redistribution or contest submission with these parameters requires license compatibility; no external files were submitted.
- The competition PDF §§2–5 permits generic small-network assets up to 100 MiB and use of the original model and temporary hooks during compression. Base Qwen weights must be untouched. The implementation adds the LoRA output to each projection **activation** during the eight-token forward, then removes every hook. q/k/v/o and gate/up/down use alpha/rank = 2. An inference-only model fresh from disk handles all subsequent questions. An independent decoder instantiated with `model=None` inflates the transmitted bytes, reconstructs the padded layers and masks, and evaluates no Qwen weights. Generic learned embeddings and an independent fixed decoder fit the documented fixed-parameter interface. The rules do not explicitly adjudicate third-party adapters, the license status of this competition, or synthetic entries with shifted RoPE; these variants are research prototypes.
- Each restore token attends causally to all full original KV and earlier restore tokens at positions S through S+7. Eight slots per layer/head are reserved before global eviction. Every restoration value and all per-article state used by decompression travel in the payload. The unmodified evaluator presents the first question token at S. We therefore rotate **every reconstructed key**, including synthetic and original keys, by -8. Relative query/key phases then match the paper's decoder at S+8. Values and mutual positions among future question tokens are preserved. Rounding this rotation to BF16 adds some numerical error. A sampled FP32 dot-product identity check runs on each article. Masked padding precedes the visible restoration block; all future tokens remain visible. Both width and visible-count limits are checked.
- The official selection diagnostic uses the pinned upstream Python methods for the 2,048-token replay prompts, BF16 KVzip+ scores, four sinks, and global eviction followed by per-layer distribution. Locally we physically pack the surviving entries and run the same competition-style evaluator. The diagnostic uses a fresh cache for each replay chunk; this is equivalent to discarding each chunk's replay KV after scoring. The production selection uses the unmodified 1,024-token plus3_fast scorer with its four sink and eight tail anchors.
- Internal attention kernels use the ordinary local Qwen BF16 model. RTX 5090 measurements are unavailable on this Slurm installation. Torch allocated peak and process high-water CPU RSS accompany the H200 timings. Reuse of a pass across arms charges its measured time to each. The published checkpoint's pretraining cost is external and excluded from the local GPU ledger.

## Reproduce the pilot

Use the environment prepared by `bench/setup.sh`, the original delayed-question development manifest, and its historic BF16 scores. Download the pinned public resources once before going offline.

```bash
export KV_WORK=/work/$USER/edgeai-kv
dst="$KV_WORK/neural_restore/upstream"
mkdir -p "$dst"
curl -fL https://huggingface.co/higokri/RestoreKV/resolve/dbe67ced867b36af1254f75737728f648fe98fed/qwen3-8b_restorekv_plus.pt -o "$dst/qwen3-8b_restorekv_plus.pt"
curl -fL https://raw.githubusercontent.com/NVIDIA/kvpress/0c911702741198df6f5120efe9b4302b6969d849/kvpress/presses/kvzip_press.py -o "$dst/kvzip_press.py"
"$KV_WORK/env/bin/python" bench/neural_restore/freeze_pilot.py
"$KV_WORK/env/bin/python" bench/neural_restore/build.py
sbatch --parsable --array=0-7 bench/neural_restore/job.sbatch
```

The build asserts the published checkpoint digest; the official diagnostic loader verifies its source digest and reuses only scoring/eviction methods. Each array task runs separate prepare, encode, and decode processes. Encode reads a tensor list of article prefixes. Evaluation records exact prefix hashes and checks historical sample IDs, BF16 denominators and raw bytes. The checkpoint in the upstream folder and each variant's `compress.py` and `assets.pt` remain on shared storage. For a completed array, run `"$KV_WORK/env/bin/python" bench/neural_restore/report.py pilot JOB_ID`; pass multiple job IDs when different shards finish in different arrays. The report generates actual aggregate compression, confidence intervals, Pareto points, task/sample deltas, resource statistics and asset hashes.

## Independent implementation check

Run `sbatch --array=0 bench/neural_restore/job.sbatch verify`. On a synthetic 4,096-token prefix, a separately constructed reference LoRA layer reproduced all 589,824 BF16 restoration elements exactly. The native-format and contest-format caches yielded the same next-token argmax after the rotary translation (one probe, KL 0.000429). See [verification.json](results/verification.json). This check changes no benchmark inputs.

For the prespecified asymmetric diagnostic, `mixed.py k10-b3-r16 2 4` and `mixed.py k10-b3-r16 4 2` build the K2V4 / K4V2 research packages. For the lossless test, run `planes.py k10-b3-r16`, then submit `job.sbatch planes` as a single-element array. Each mode reconstructed identical tensors and full greedy answers on three paired cases. The plane layout enlarged aggregate serialized storage by 0.478%, and was not selected. Ordinary zlib remains directly importable in Python 3.13; the earlier native Zstd dependency is outside the competition whitelist. The underlying scalar codec already delta codes positions and stores K/V scales separately.

The `ARMS` environment variable is a comma-separated list of package names. `IDS` selects a frozen ID list, `MANIFEST` a path relative to KV_WORK, `REFERENCE` an existing denominator run, and `N_SHARDS` the number of array elements (default 8). Set variables in the shell environment before calling sbatch so commas pass unchanged. `manifests.py` freezes the length-eligible 98 development rows, the complementary 74, and each existing 100-row validation cohort. Pass `--arms` to report.py to join only common configurations. `ledger.py JOB1 JOB2 ...` reads allocation, including charged failures, from sacct. `plot.py` uses Matplotlib on the analysis host and reads only the aggregated result files.

The final validator adds a strict question-release boundary. After the producer exits, a fresh consumer per article reconstructs *all four candidate caches* from packets before opening any question or label file. It temporarily stages the BF16 tensors on CPU, then scores using an untouched Qwen model. Those harness-only host transfers and extra model loads are excluded from per-question codec timings; observed process RSS includes the staging buffers. The development harness provides only the packet to an independent decoder initialized with no Qwen model or tokenizer, while its outer scoring process holds the delayed question. Any validation shard that started on the development-style consumer is repeated with the stricter consumer. Use only sealed rows for frozen B/C scores.

## Frozen results and commands

[Decision and storage breakdown](results/decision.md) · [All 17 pilot settings](results/refine/report.md) · [98 development cases](results/development/report.md) · [200 validation cases](results/validation/report.md) · [Pareto figure](results/pareto.pdf) · [Actual file hashes and shared-storage paths](results/validation/assets.csv).

Run `bash bench/neural_restore/run_reports.sh` to reproduce the completed reports with the recorded Slurm results. Run `plot.py` with Matplotlib installed to regenerate the PDF. To repeat the 200-case frozen experiment, use the following two commands after building the packages. Only read results after both arrays finish. The previous validation baseline used path-based torch.save archives; this experiment uses an open binary file object for every arm. All ratios use the actual file length from the corresponding run. Historical greedy predictions match 98/98 development and 200/200 validation baseline outputs.

```bash
export N_SHARDS=16
export ARMS=plus3_fast,k10-b3-r0,k10-b3-r16,k10-b3-r4
IDS=B.json MANIFEST=highrate_v1/confirm-set.json REFERENCE=highrate_v1/1013376 sbatch --array=0-15%4 --time=00:15:00 bench/neural_restore/job.sbatch
IDS=C.json MANIFEST=highrate_v1/audit-set.json REFERENCE=highrate_v1/1013212 sbatch --array=0-15%4 --time=00:15:00 bench/neural_restore/job.sbatch
```

The models and predictions from B/C are for evaluation only. The adapters were frozen throughout. The full paper and upstream training code distinguish the self-study training mixtures from QASPER evaluation; original pretraining data identity cannot be checked against unknown official examples. The best existing submission package remains [plus3_fast](../../highrate/submissions/conservative/). Under [CC BY-NC 4.0](https://creativecommons.org/licenses/by-nc/4.0/), the upstream assets are attributed as described above.
