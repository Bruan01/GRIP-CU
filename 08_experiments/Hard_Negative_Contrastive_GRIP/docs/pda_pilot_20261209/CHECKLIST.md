# PDA pilot checklist

## Step 0

- [x] Verify task and bank row counts, fields, hashes, candidate eligibility, and absence of prompt options.
- [x] Verify 200 token-boundary samples per backbone with the actual dataset and collator.
- [x] Audit all 27,981 full-context negative sequences per backbone, first divergences, deduplication, and `logits[pos - 1]` shift.
- [x] Record the Llama EOS-as-pad label mask without changing `L_gen`.

## Before Stage 1

- [x] Implement `L_branch` using full-context branch tokens from the input text.
- [x] Add the three hand-built examples and assert nonzero gradients only at divergence-position logits.
- [x] Assert the PDA-Zero Trainer path makes exactly one model forward per microbatch.
- [x] Run requested unit tests and freeze source/config/input hashes into one campaign contract.
- [x] Resolve guardenv CUDA access and run the requested 0.5B entry smoke without touching archived assets.
- [x] Verify Stage 1 adapter/bank identities and four run directories are isolated.

## Stage 1 gate

- [x] Run the four seed-2026, 32-step validation screens with checkpoint interval 4 and contract-checked resume.
- [x] Emit the complete validation comparison table.
- [x] Apply the supplied Go/No-Go conditions on validation only.
- [x] No condition passed; stop and analyze 20 validation errors without starting the three-seed expansion.

## Stage 2 and final test

**Blocked by the predeclared Stage 1 no-go.** No three-seed training, paired t-test, or test-set evaluation was started.

- [ ] Lock at most two methods from validation.
- [ ] Run seeds 2026/2027/2028 only after the Stage 1 gate passes.
- [ ] Lock adapters, evaluator, test cohort, and command before the final one-time test evaluation.
- [ ] Report per-seed values, mean ± sample SD, paired t, two-sided p, 95% CI, and win counts.
- [ ] Record contract hashes, adapter paths/hashes, and all interruption/resume audits.

