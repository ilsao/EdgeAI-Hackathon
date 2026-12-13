# Frozen evaluation protocol for the next codec after replay195

Use the RACE train panel (240 prefixes, five queries each) and LongBench dev
(240 documents) with the same development split as replay195. Reference
delayed runs 1025808 and 1025771 provide paired outputs and bf16 scores.
The ablation is a distortion diagnostic with oracle rows, never a codec.

Screen delayed contenders against the deployed equal-weight probes on
three criteria simultaneously. Require at least 952 correct RACE queries,
LongBench dev performance at least 101.47809326986297, and cost no larger
than the reference (approx. 0.33732), with a strict improvement somewhere.
The cost in gain_dev.py combines 30-row subsample risks at weights
0.25/0.50/0.25 (benchmark metric, contains, exact) with 0.4 times RACE
error. KL is a diagnostic. Compare candidates on their actual measured
torch.save size separately from the budget proxy used for screening.
All held-out full evaluations wait until code and asset lock. Earlier
aggregate results on those same fixed evaluations are known.

PQ residual maps train on unlabeled RACE articles with the existing
calibration split and seed 772361. Only the prefix is used. Test the three
maps from pqmap.py without interpolation. The weights replace no current
asset and must fit in the remaining 4,093,307 bytes of the 100 MiB limit.


For full prompts test the response to shifting pre-tail attention by +/-0.6875
on low-margin cases only. Use the same two branches of replay195, differing
only in whether the alternative candidate is preferred. Recompute both
branches for the union of disagreements and grade complete greedy outputs.
On unaffected inputs reuse archived matched LongBench dev, and detail194
RACE (the latter is a proxy control, use only paired changes). Advance only
if the changed cases improve RACE and do not lower LongBench dev. Require
reproduction of the archived LongBench baseline before any such advancement.
 
Check a second direct hypothesis for low-margin prompts. When both candidate
tokens are likely to complete the response, compare four context windows.
Otherwise either retain the deployed contrast or use the symmetric attention
perturbation. Test a probability-weighted interpolation and a version taking
the joint probability of termination into account. These components were
suggested by the prior development runs and thus have selection bias. Apply
the same paired full-generation gate, preferring gains on both metrics.

Before the final build, separately screen a follow-up to the sign trial.
Keep all deployed low-rank factors. Use at most half the net PQ stream
savings after reserving another 4096 bytes. Compare the same three row
rankings against equal under the unchanged delayed gate. Use only a
passing correction. Keep the initial choice in release.json for provenance.
