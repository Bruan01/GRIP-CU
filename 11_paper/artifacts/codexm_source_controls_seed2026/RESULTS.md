# CoDEx-M source controls

Qwen2.5-7B-Instruct; seed 2026; 10,311 test questions; fixed ten-choice candidate ranking. Full SC-CL-9 is the existing reference. The two Random-9 controls were trained with the frozen 32-update configuration. This is a single-seed, fixed-configuration comparison, not an equal-HPO or equal-FLOPs study.

## Main metrics

| Method | Direct EM | H@1 | MRR | H@3 | H@10 |
|---|---:|---:|---:|---:|---:|
| Full SC-CL-9 | 96.5765% (9,958/10,311) | 96.7219% | 98.2203% | 99.7381% | 100.0000% |
| Uniform Random-9 | 96.2370% (9,923/10,311) | 96.5474% | 98.1281% | 99.6897% | 100.0000% |
| Full-quota-matched Random-9 | 96.5183% (9,952/10,311) | 96.5668% | 98.1417% | 99.6703% | 100.0000% |

Direct EM is free generation. H@1/MRR/H@3/H@10 rank the fixed ten-choice candidate list and must not be presented as full-relation filtered ranking.

## Paired item uncertainty

The paired bootstrap resamples the same 10,311 questions jointly across arms (20,000 replicates, seed 20261129). Intervals below are nominal percentile 95% CIs in percentage points; they are not multiplicity-adjusted and quantify test-question sampling uncertainty only.

| Contrast (left − right) | Direct EM Δ pp [95% CI] | H@1 Δ pp [95% CI] | MRR Δ pp [95% CI] | H@3 Δ pp [95% CI] |
|---|---:|---:|---:|---:|
| Full − Uniform | +0.3394 [+0.1552, +0.5237] | +0.1746 [+0.0097, +0.3394] | +0.0922 [+0.0052, +0.1805] | +0.0485 [−0.0194, +0.1164] |
| Full − quota-matched | +0.0582 [−0.1067, +0.2231] | +0.1552 [+0.0000, +0.3200] | +0.0785 [−0.0013, +0.1597] | +0.0679 [+0.0194, +0.1261] |
| Quota-matched − Uniform | +0.2813 [+0.0873, +0.4752] | +0.0194 [−0.1649, +0.2037] | +0.0137 [−0.0822, +0.1096] | −0.0194 [−0.0873, +0.0485] |

Exact two-sided McNemar tests were run for Direct EM, H@1, and H@3, with Holm correction across all nine planned tests (three contrasts × three binary metrics). For Direct EM, Full vs Uniform has 65 rescues/30 regressions (raw p=0.000425; Holm p=0.00382); Full vs quota-matched has 42/36 (p=0.57159; Holm p=1.0); quota-matched vs Uniform has 66/37 (p=0.00554; Holm p=0.04429). No H@1 or H@3 contrast remains significant after this Holm correction. Full vs quota-matched H@1 and H@3 have nominal positive differences, but neither supports a multiplicity-adjusted claim.

## Interpretation boundary

On this CoDEx-M test cohort, Full is descriptively higher than the Full-induced quota-matched control by 0.0582 pp Direct EM (six net questions), 0.1552 pp H@1, and 0.0785 pp MRR. The Direct EM paired CI includes zero and the corrected McNemar result is not significant. This is not evidence of equivalence, and it does not identify an independent causal gain from structural or violation-based candidate identity selection. The quota control matches per-question `floor(log2(train edge count))` frequency-bin composition induced by Full; it is not an independent frequency-only sampler. The quota-matched arm is itself above Uniform on Direct EM in this one-seed comparison, while its H@1/MRR differences are small and uncertain.

Limitations: one seed; previously selected Full configuration; no equal-HPO/equal-FLOPs comparison; prior project exposure to the original test split; fixed ten-choice ranking; train-known-positive filtering cannot exclude unknown positives. Bootstrap intervals do not include seed or model-selection uncertainty. See `paired_inference.json` for all paired counts, intervals, and p-values; `compute_paired_uncertainty.py` reproduces that analysis from `paired_all_methods.csv`.
