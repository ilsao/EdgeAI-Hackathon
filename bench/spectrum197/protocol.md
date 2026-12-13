# Development after key196

Keep the existing paired RACE and LongBench development screens. No new
validation examples, references or per-item scores are inputs to selection.
Use equal as control for delayed queries and stop.balance for full prompts.
A delayed improvement must retain or improve the equal scores on RACE,
LongBench and the fixed 30-item risk cost, with at least one strictly better.
Keep the same document splits, seed and denominators as key196. Additional
storage for sign updates is only a screening allowance. Deployment also
requires recovering the space so the verified overall ratio does not fall.
Screen the joint least-squares step, a veto from each probe family, and
requiring descent from both families for a full-amplitude row correction.


Fit per-head non-local Value corrections on 128 calibration articles
(prefix mixtures from training.examples, seed 772361, with RACE development
documents excluded). Use the eight most similar shared latents. Compare
ordinary residual regression, attention-output regression on five calibration
suffixes per prefix, and 40/60 blending of normalized objectives. No labels.
Apply corrections after the existing low-rank regression, without changing
any packet fields. Only consider a release if the paired delayed gate passes.

For uncertain full prompts compare prefill attention-based selection of a third
of the distant blocks and repetition of 128 or 256 tail tokens. Keep
stop.balance as reference. Run actual generation for both possible branches
on the union of cases whose decisions change. A direct contender must improve
RACE with no LongBench loss or improve LongBench with no RACE loss. Prefer
improving both. Record any drift from the archived reference.

Per-document adjustments use four existing FP16 scale fields, leaving
every shared index fixed. Fit a diagonal attention approximation for each
head and solve one 4x4 system per token. Compare row error, Value readout
and joint attention variants. The pre-existing low-rank maps stay frozen.
The same delayed selection gate applies.

A second direct test projects seven intermediate layers onto the original
model's two leading tokens using the final normalization and output head
during compression. Estimate contrast, a mid-to-late evidence update, late
averaging or a single-layer trend. Compare with the same generation gate.

Use excess attention readout error, after the frozen low-rank correction,
to make integer adjustments of at most eight levels of the original INT8
boundary Values. Compare fitting just the first four rows or all eight
with independent improvement on both query groups, or a joint objective
on all eight. Keep scales unchanged. Same delayed gate. Select the lowest
cost eligible delayed candidate and the highest RACE accuracy among eligible
direct candidates, with LongBench as tie breaker.

Test a final perturbation of relative position on uncertain choices. Recompute
the last 256 input tokens with RoPE positions shifted by plus and minus
1, 16 or 128. Preserve offsets within that block, actual cache indices and
causal visibility. Mix half of the estimated change into the reference gap.
Also screen their equal-weighted mean. Retain the same paired gate.

After choosing the generation paths, additionally try coding the shared
INT4 vector modulo 16 relative to one earlier vector. Compare the actual
torch.save cost with the same multi-reference stream, including link indices,
probability tables and any rANS states. Require exact restoration on all
twelve comparisons, no larger packet on that panel and lower overall bytes.
