# PDA pilot — Step 0 read-only audit

**Status:** Read-only audit completed. No production code was changed and no training or new test-set evaluation was started during Step 0. Machine-readable tokenizer results are in [`step0_tokenization_audit.json`](step0_tokenization_audit.json).

## 1. Training data and candidate source

Both backbone-specific task files contain 12,136 QA strings and 295,613 context strings. Each QA entry is a serialized chat string with a gold `<answer>...</answer>` span; it is not a structured object containing prompt options.

| Backbone | Training task file | SHA-256 | Candidate bank | Bank SHA-256 |
|---|---|---|---|---|
| Qwen2.5-7B-Instruct | `08_experiments/Hard_Negative_Contrastive_GRIP/results/hpo/nell_fb_guard_20261029/fb15k237_2/assets/grip_fb15k237_2_tasks_train_pair_repaired.json` | `596509a27d3a0f3e4192d547d699a615e9d58c59af90c150951af76e4a336014` | `08_experiments/Hard_Negative_Contrastive_GRIP/results/hpo/stage2_three_dataset_20261030/fb15k237_2/assets/k9/counterfactual_bank.jsonl` | `bbb24960d747f12a6120f541afbc409a3fef4c922e9ae044e316d8fe2952c71c` |
| Llama-3.1-8B-Instruct | `/mnt/e/GRIP-CU/artifacts/llama_four_20261111/fb15k237_2/task.json` | `a0bbb19a7272cedbb5a08a4d0c005775920f5b9766c7fe301c858956d96601a4` | `/mnt/e/GRIP-CU/artifacts/llama_four_20261111/fb15k237_2/bank/counterfactual_bank.jsonl` | `a52d0f81fe509a9b0fdd274a6f228586dc4d0c747e462b0f4c01f624b8ae40cf` |

Each bank has exactly 3,109 unique question rows, exactly nine distinct negatives per row, no gold among the negatives, and train-only provenance. The Qwen and Llama banks differ and will remain backbone-specific. Bank rows expose `question_id`, `positive_relation`/`gold_relation`, `negative_relations`, `hard_negative_relations`, `uniform_negative_relations`, `selected_negatives`, split/filter metadata, K, and sampling parameters.

An exhaustive prompt scan found **zero** exact mentions of any bank negative and zero explicit options-list markers in the 3,109 eligible prompts. The prompts do not contain a 10-way list, so there is no `in_prompt_negs` parser to write. Per the source rule, PDA will use each backbone's frozen Full bank `B(q)`.

The eligibility set is 3,109 (`train_only=true`; task SHA matches; `test_used=false`; `validation_used=false`). The remaining 9,027 QA divide into:

| Non-eligible task type | Count | Candidate loss |
|---|---:|---|
| Entity/other generation QA | 8,214 | None; preserve existing `L_gen` |
| Yes/no generation QA | 432 | None; preserve existing `L_gen` |
| Relation-worded QA whose gold is outside the 233-label train relation vocabulary | 381 | None; preserve existing `L_gen` |

The 381 relation-worded rows were checked against the train-only relation vocabulary. All 3,109 eligible relation rows have a gold in that vocabulary; all 381 out-of-vocabulary rows are outside eligibility.

## 2. Token boundary and supervision audit

The initial Step 0 snapshot used each base tokenizer's default PAD. A source-aligned follow-up now repeats the check with the exact PAD initialization in `get_hf_llm_tokenizer` (weights not loaded), the production `ListedQADataset`, and the production `ListedDataCollator`. The complete 3,109-row bank and 27,981 negatives were tokenized as `prompt + <answer> + relation + </answer> + the task's end marker`. Detailed output is in [`step1_target_dataset_audit.json`](step1_target_dataset_audit.json).

| Production-loader check | Qwen | Llama |
|---|---:|---:|
| Actual PAD token | `[PAD]` (151665) | `<|finetune_right_pad_id|>` (128004) |
| Candidate eligible QAs with parsed branch targets | 3,109/3,109 | 3,109/3,109 |
| Full-context negative pairs with a unique divergence | 27,981/27,981 | 27,981/27,981 |
| Unstable candidate prompt prefixes | 0 | 0 |
| Distinct active divergence positions checked after real left-padding collator | 5,193 | 5,275 |
| Divergence positions masked by `labels == -100` | 0 | 0 |
| Positive-label mismatches / out-of-range causal positions | 0 / 0 | 0 / 0 |
| Deterministic 200-row input/label mismatches | 0 | 0 |

**Correction to the base-tokenizer snapshot:** the training loader overrides the default tokenizer PAD before adapter training, so the earlier observed Llama `<|eot_id|>` mask was not the training configuration. The production initialization uses a dedicated PAD on both backbones; the follow-up confirms every divergence label is active. `L_gen` and the collator remain unchanged.

## 3. First-divergence extraction and causal shift

The complete bank audit found a unique first difference for every negative. There were no identical candidate sequences, no strict-prefix pairs, no unstable prompt prefixes, no out-of-range causal positions, and no label mismatch at the gold token used by a divergence. For each target token at absolute input position `pos = prompt_len + t`, the checked predictive logit is `logits[pos - 1]`.

| Backbone | Valid pairs | `t=2` | `t=3` | `t=4` | `t=5–8` | Offset-aware first-content-token pair divergences |
|---|---:|---:|---:|---:|---:|---:|
| Qwen | 27,981/27,981 | 18,682 (66.77%) | 8,861 (31.67%) | 331 (1.18%) | 107 (0.38%) | 12,207 (43.63%) |
| Llama | 27,981/27,981 | 18,424 (65.84%) | 9,048 (32.34%) | 388 (1.39%) | 121 (0.43%) | 12,473 (44.58%) |

Indices are relative to the pre-`<answer>` prompt, so the target begins with `<answer>`. Offset-aware first-content counts require the first token overlapping relation text to occur at the same index for gold and negative. Tokenizers sometimes merge the closing `>` with the first gold subword but not the negative subword; those cases diverge at `t=2` even though the negative's first relation-overlapping token is at `t=3`. The loss implementation must use the audited full-context token sequences, not independently tokenized relation strings, for branch tokens.

The production dataset rebuild exactly reproduces the initial exhaustive distributions, deduplicated token totals, and active-position counts: Qwen `t={2: 18682, 3: 8861, 4: 331, 5: 62, 6: 15, 7: 8, 8: 22}` with 17,895 unique branch competitors; Llama `t={2: 18424, 3: 9048, 4: 388, 5: 66, 6: 27, 7: 11, 8: 17}` with 18,162 unique competitors. The collator audit also covers left-padding offsets before applying the causal shift.

At a shared `(question, t)` branch, competing negative token IDs will be deduplicated. The exhaustive audit found 10,086 duplicate branch-token occurrences to remove for Qwen and 9,819 for Llama.

## 4. Frozen Stage 1 adapters

| Backbone | Reused Stage 1 adapter | Adapter SHA-256 |
|---|---|---|
| Qwen2.5-7B-Instruct | `08_experiments/Hard_Negative_Contrastive_GRIP/results/hpo/nell_fb_guard_20261029/fb15k237_2/b1/stage1_adapter` | `abf0a81b197b10d15c567c0877345035092dd4c6123905149d61c37643407130` |
| Llama-3.1-8B-Instruct | `/mnt/e/GRIP-CU/artifacts/llama_four_20261111/fb15k237_2/s1/s1_adapter` | `cf409ab6a3c031a3d2a1fa9f8c50edc00f5567f811939d25aca36a1e915f26f2` |

Both adapters and both candidate banks are read-only inputs. At the end of this read-only Step 0 audit, the campaign contract had not yet been created. Before the first PDA training run, the source/config/input/runtime snapshot was frozen as `0c9bb3e5a43a2954d73212be1d54c26a4d2fb426426ac5df0df33f3dd42e6f6f`; all four Stage 1 arms and resumed runs retained that same hash. See [`FINAL_REPORT.md`](FINAL_REPORT.md) for the run and interruption audit.

## 5. Evaluation boundary and environment

No test data was loaded or newly evaluated during this audit. To honor the test-only-once rule, all four Stage 1 screens and the Go/No-Go decision will use the validation split; the test split will remain sealed until the method is locked. The requested screen thresholds will be applied to validation metrics and labeled as validation results.

At Step 0, the configured interpreter was `/home/kieran/miniconda3/envs/guardenv/bin/python` (Python 3.10.19, Torch 2.13.0+cu130, Transformers 5.20.1); the first shell did not expose CUDA. After the runtime was corrected, the same Qwen2.5-0.5B smoke was rerun with the RecurrentGRIP code root and repository paths on `PYTHONPATH`. It exited successfully with 45/45 training steps, CUDA evaluation on `cuda:0`, a saved adapter, and predictions under `/home/kieran/grip-cu-runs/recurrent_smoke_20261209/results/guardenv_qwen05b_smoke_20261209_01_qwen05b_smoke/`. This smoke validates environment and entry-point imports; its single-example answer quality is not evidence for the PDA task.

