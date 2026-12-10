# PDA pilot plan

## Selected method

Add a prefix-divergence loss that reads shifted logits from the same `L_gen` forward. It compares the gold token against de-duplicated negative tokens at each first-divergence node. The existing sequence-level candidate loss remains unchanged for `PDA-Joint`; `PDA-Zero` disables it.

## Code and artifact map

- Production change: `src/hard_negative_grip/losses.py` and the minimal data/Trainer wiring in `src/hard_negative_grip/listed_training.py`.
- Unit tests: `tests/test_prefix_divergence.py`, including the three requested token-sequence examples, causal shift, gradient locality, and one-forward assertion.
- Immutable input adapters and banks: paths and hashes in `STEP0_AUDIT.md`.
- Source docs and audit: `docs/pda_pilot_20261209/`.
- Run artifacts: ignored, isolated `results/pda_pilot_20261209/`; no historical output path is reused.

## Screen and stop contract

- Stage 1: seed 2026, 32 optimizer steps, four fixed arms in order: Llama Zero, Llama Joint, Qwen Zero, Qwen Joint. Branch coefficient 0.5, branch temperature 1.0; Joint keeps the existing sequence objective at coefficient 0.1123 and temperature 0.8864. Use each backbone's frozen Full bank.
- Save every 4 optimizer steps, retain the eight checkpoints, and resume only when the root campaign contract hash matches exactly. Contract changes after an abnormal interruption invalidate that run; archive it and restart from step zero.
- Evaluate Stage 1 on validation only. Apply the supplied Go/No-Go thresholds there and select no more than two methods using validation. If no strong gate passes, stop and analyze 20 validation errors.
- If the gate passes, run the selected method(s) for seeds 2026/2027/2028. Do not inspect the test split until methods, adapters, metrics, and the test command are locked. Then perform one final test evaluation for the locked cohort and paired seed-level t-tests.

## Comparison and reporting

Report Direct EM, Trie EM, Rerank H@1/MRR/H@3, Gold Margin, in-list rate, training wall time, adapter identity, checkpoints, resume events, and the immutable `contract_sha256`. Baseline values supplied by the user remain historical references; all new validation metrics are labeled by split. Do not infer significance from query counts; paired t-tests use the three training seeds.

