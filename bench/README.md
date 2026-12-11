# Qwen3-8B LongBench v1 experiment

For the current submission packages, see the [project README](../README.md). For the query-agnostic high-rate benchmark with questions supplied after prefill, see the [reproduction guide](highrate/RESEARCH.md) and [held-out submission results](highrate/results/submissions.md).

## Experiment reports

| Experiment | Reports |
| --- | --- |
| CompressKV and calibration | [Original baseline](results.md) · [Bilingual](bilingual-results.md) · [Calibration scale](scale-results.md) · [192 English passages](english192-results.md) |
| Retention, quantization and prompts | [Retention and precision](frontier-results.md) · [Kitty and MixKVQ](channel-results.md) · [Full-position controls](full-positions-results.md) · [Delayed questions](prompt-audit-results.md) |
| KVTC, D2O and attention methods | [KVTC](kvtc-results.md) · [D2O](d2o-results.md) · [xKV, PuzzleKV and RazorAttention](papers-results.md) |
| RazorAttention combinations | [MixKVQ](razor-mix-results.md) · [PuzzleKV comparison](razor-mix-puzzle-results.md) · [Four combined configurations](razor-factor-results.md) · [Conditional gains](razor-stack-results.md) · [Guarded extensions](guard-extensions-results.md) |

## Original benchmark

Run commands from the repository root. Set `KV_WORK` to a shared directory visible on every worker (default `/work/$USER/edgeai-kv`). Allow 200 GiB for temporary serialized caches, in addition to the model, data and Python environment. Complete one run before reusing the same directory.

```bash
export KV_WORK=${KV_WORK:-/work/$USER/edgeai-kv}
bash bench/setup.sh
sinfo -a -o '%P %a %G' | grep h200_256gpu
prep=$(sbatch --parsable bench/job.sbatch prepare)
cal=$(sbatch --parsable bench/job.sbatch calibrate)
smoke=$(sbatch --parsable --dependency=afterok:$prep:$cal bench/job.sbatch smoke)
run=$(sbatch --parsable --array=0-7%8 --dependency=afterok:$smoke bench/job.sbatch evaluate)
report=$(sbatch --parsable --dependency=afterok:$run bench/job.sbatch report)
echo "$prep $cal $smoke $run $report"
```

When submitted from the repository root, Slurm writes `logs/slurm/slurm-%A_%a.out`. The report is `bench/results.md`. The sample manifest and per-shard predictions, task scores, actual sizes and timings live under `$KV_WORK`. All four configurations use the same 100 v1 examples and task-specific output caps. The evaluation harness stores the greedy first token computed during prefill and evaluates subsequent tokens against restored KV in a fresh process. The official competition runner was unavailable. The benchmark measures H200 allocator peak and elapsed time including filesystem I/O. Each configuration is charged the common prefill time.

The root submission retains 5% of positions on average. The benchmark also runs the same class with its fraction set to 0.015. The standalone 4-bit submission is in `compresskv_kivi/`. Pair each version's `compress.py` with its adjacent calibrated `assets.pt`. The selector uses four query heads per layer. Synthetic calibration ranks heads by last-query attention mass on marked evidence spans and allocates capacity by projected attention-output error from a separate set of passages. This is a simplified calibration for Qwen3. The 4-bit implementation keeps the most recent eight selected positions exact.

[CompressKV](https://arxiv.org/abs/2508.02401) · [KIVI](https://arxiv.org/abs/2402.02750) · [LongBench](https://github.com/THUDM/LongBench)


## Bilingual head calibration

After the original benchmark, run the paired comparison on the same manifest. Calibration replaces 12 of the 24 English ranking passages with independent Chinese synthetic passages and reuses the original layer weights. Each shard evaluates the original and bilingual INT4 codecs against the same prefill.

```bash
sinfo -a -o '%P %a %G' | grep h200_256gpu
cal=$(sbatch --parsable bench/job.sbatch bilingual-calibration)
pair=$(sbatch --parsable --array=0-7%8 --dependency=afterok:$cal bench/job.sbatch bilingual)
sbatch --dependency=afterok:$pair bench/job.sbatch bilingual-report
```

The bilingual submission lives in `compresskv_kivi_bilingual/`. Aggregate and per-task results are written to `bench/bilingual-results.md`.

## Calibration size and diversity

A reuses the stored English control from the bilingual experiment. B uses 96 English direct lookups, C uses 96 English passages split evenly across four retrieval tasks, and D continues B's head-score accumulation with 96 Chinese direct lookups. All three new arms reuse A's layer weights and submission code.

```bash
sinfo -a -o '%P %a %G' | grep h200_256gpu
bd=$(sbatch --parsable bench/job.sbatch calibrate-scale BD)
c=$(sbatch --parsable bench/job.sbatch calibrate-scale C)
run=$(sbatch --parsable --array=0-7%8 --dependency=afterok:$bd:$c bench/job.sbatch scale)
sbatch --dependency=afterok:$run bench/job.sbatch scale-report
```

See `bench/scale-results.md` for the paired results. Each directory under `calibration_variants/` contains the submission files for its experiment.

For the 192-English control E, run `calibrate-scale E`, then run the `english192` job as an eight-shard array after successful calibration, followed by `english192-report`. D and E share each evaluation prefill. E's second batch uses D's seed and the English rendering of the same 96 synthetic records.

## Fixed-D retention and selection experiment

Use the existing D calibration assets and original manifest. Run the seven arms on the same prefills and measure the reversible compression wrapper before decoding. Each reported ratio uses the actual serialized bytes.

```bash
sinfo -a -o '%P %a %G' | grep h200_256gpu
run=$(sbatch --parsable --array=0-7%8 bench/job.sbatch frontier)
sbatch --dependency=afterok:$run bench/job.sbatch frontier-report
```

The settings, scores and per-task breakdown are in `bench/frontier-results.md`. The harness captures 32 recent queries for all arms; only W05, G05 and G04 use more than the last eight. D05 and B05 select the same positions. Each G arm retains the same number of positions in every KV head of a layer, so restoring its tensors requires no per-head mask.

## Fixed D retention, selection and precision

Use the previously calibrated D assets and the original 100-question manifest. The frontier array evaluates selection, retention and the bf16 control. The frontier3 array tests 3-bit and 5.5% retention variants. Each array also checks byte-for-byte reversibility of level-1 DEFLATE and measures the wrapped torch.save size.

```bash
sinfo -a -o '%P %a %G' | grep h200_256gpu
four=$(sbatch --parsable --array=0-7%8 bench/job.sbatch frontier)
three=$(sbatch --parsable --array=0-7%8 --dependency=afterok:$four bench/job.sbatch frontier3)
sbatch --dependency=afterok:$three bench/job.sbatch frontier-all-report
```

The combined matched comparison is written to `bench/frontier-results.md`.

The standalone grouped-KV-head variant is in `calibration_variants/D_grouped/`. It uses the frozen D assets, 32 scoring queries, eight exact tail positions, and a level-1 DEFLATE wrapper. To measure the actual submission including entropy coding and decoding, run the `packed` mode as an eight-shard array, then run `packed-report` after it and the previous frontier jobs succeed. The P50/P55/P60 entries in the report use 5%, 5.5%, and 6% retention.

## Kitty, MixKVQ and Kitty with MixKVQ scoring

Use the stored P50 predictions as the baseline. The channel experiment runs three native bit allocations and three independently capacity-matched allocations with frozen D token selection. The submission codec is in `calibration_variants/D_channels/`; its class-level `recipe` is (score rule, number of BF16 key channels, number of INT4 key channels, value bit width). All other key channels use INT2. The six exact recipes and synthetic calibration totals are in `bench/channel-recipes.json`.

```bash
sinfo -a -o '%P %a %G' | grep h200_256gpu
cal=$(sbatch --parsable --array=0-7%8 bench/job.sbatch channels-calibrate)
lock=$(sbatch --parsable --dependency=afterok:$cal bench/job.sbatch channels-freeze)
run=$(sbatch --parsable --array=0-7%8 --dependency=afterok:$lock bench/job.sbatch channels)
sbatch --dependency=afterok:$run bench/job.sbatch channels-report
```

The calibration grid reuses per-pair compressed key streams, separately compressed value planes, channel permutations and tail streams. Their lengths add exactly for each recipe. The calibration probe checks torch.save framing against serialized objects. Short groups and constant channels are covered by on-worker tests. The procedure uses our offline prefill cache interface, frozen eight-position tail and 32-query score window. [Kitty](https://arxiv.org/abs/2511.18643) · [MixKVQ](https://github.com/ZeroNLP/MixKVQ)

To export any measured arm as a standalone submission, run `python bench/export_channels.py ARM NEW_DIRECTORY` with one of KIT, MIX, HYB, KMT, MMT or HMT. The output directory contains `compress.py` and `assets.pt`.
