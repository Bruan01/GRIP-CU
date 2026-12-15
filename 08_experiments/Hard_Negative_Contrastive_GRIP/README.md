# Hard-Negative Contrastive GRIP

**[最新正式报告 · 2026-12-14](results/archive/ccfb_stage1_seed2026/REPORT.md)**　|　[结果文件说明](results/archive/ccfb_stage1_seed2026/README.md)　|　[论文修订计划](PAPER_STORY_AND_REVISION_PLAN.md)

本目录的主实验比较 B1 与 Soft-Mix 的关系预测表现。Stage 1 已完成全部 8 组主比较和 Qwen / FB15k-237 的两项额外对照。**本层的 [REPORT.md](REPORT.md) 仅记录 9 月的 H2 诊断**。引用主表请使用上方正式报告。

## 当前实验

| 内容 | 入口 |
| --- | --- |
| 外部基线补实验 · 2026-12-16（进行中） | [已核验的补充结果](results/archive/ccfb_external_seed2026/README.md) · [运行协议与复核](scripts/ccfb_external/README.md) |
| 模型、输入与解码协议 | [评测说明](scripts/ccfb_stage1/README.md) · [输入清单](scripts/ccfb_stage1/inputs.json) · [复用来源](scripts/ccfb_stage1/sources.json) |
| 结果与检验 | [模型结果](results/archive/ccfb_stage1_seed2026/models.csv) · [配对统计](results/archive/ccfb_stage1_seed2026/paired.csv) · [逐关系结果和错误转移](results/archive/ccfb_stage1_seed2026/results.json) |
| 实现 | [候选采样与训练](src/hard_negative_grip/) · [闭集推理与统计](scripts/ccfb_stage1/) · [测试](tests/) |
| 论文 | [实验进度与版本记录](../../RESEARCH_STATUS.md) · [中英文草稿说明](../../11_paper/README.md) |

在当前目录执行以下命令即可核对正式报告。脚本读取已发布的汇总数据，不会启动训练或推理。

```bash
python3 -B scripts/ccfb_stage1/verify_archive.py --final
```

## 历史记录

| 阶段 | 当时解决的问题 |
| --- | --- |
| 9 月 · 结构负例 | [实验设计](EXPERIMENT_PLAN.md) · [进展汇报](汇报_进展与实验结果.md) · [H2 诊断](REPORT.md) |
| 10 月 · 复现与选模 | [协议勘误](论文对齐与勘误.md) · [训练前固定的规程](实验规程_跑赢论文.md) · [验证集搜索](VALIDATION_HPO.md) |
| 10 至 11 月 · 首轮迁移 | [NELL23K 与阶段汇总](RESULTS_20261030.md) · [FB15k-237](FB15K237_第二数据集实验.md) · [WN18RR](WN18RR_第三数据集实验.md) · [CoDEx-M](CODEXM_第四数据集实验.md) |
| 11 月 · 扩展实验 | [CCF B 冲刺计划](CCFB_冲刺计划.md) · [旧队列说明](CCFB_RUN_READY.md) · [Qwen 与 Top-9 对照](CCFB_seed2026_分析与Top9对照.md) |
| 11 至 12 月 · 补充对照 | [强基线、教师置换与独立确认集](results/archive/ccfb_stage1_seed2026/history/README.md) |
| 12 月 14 日 · 已恢复的中断 | [断点说明](results/archive/ccfb_stage1_seed2026/snapshots/README.md) |

<details>
<summary>早期研究问题、训练命令与环境说明（历史版本）</summary>

以下保留早期实验说明和原始命令，便于追溯当时的配置。复核 12 月主表只需上方验证命令。

Research project for adding structure-aware contrastive supervision to GRIP (In-Parameter Graph Reasoning through Fine-Tuning Large Language Models).

## Research question

Can hard negatives that preserve local relation, entity, or path structure improve GRIP's ability to distinguish the correct answer from plausible alternatives, while retaining the original generation objective and graph-specific LoRA adapter behavior?

## Working title

**Contrastive In-Parameter Graph Reasoning with Structure-Aware Hard Negatives**

This is a working title, not a novelty claim. The literature review in `RESEARCH_REVIEW.md` records the closest prior work and the boundary of the proposed contribution.

## Project layout

- `RESEARCH_REVIEW.md`: literature search, overlap analysis, and research gap.
- `EXPERIMENT_PLAN.md`: first falsifiable experiment design.
- `IMPLEMENTATION.md`: integration contract with the existing GRIP/RecurrentGRIP snapshot.
- `experiment_template.md`: per-run record template.
- `configs/`: frozen pilot configurations and planned sweeps.
- `src/hard_negative_grip/`: candidate generation, contrastive losses, and the listed Stage-2 trainer.
- `scripts/train_listed_contrastive.py`: shared Stage 1, then original GRIP vs listed contrast.
- `tests/`: unit tests for deterministic sampling, leakage prevention, losses, and listed training pieces.
- `汇报_进展与实验结果.md`: briefing, including Qwen2.5-7B official full val/test decode.
- `REPORT.md`: internal status and H2 verdict; 7B numbers summarized in §4.
- `results/`: H2 gates, 0.5B smoke, 7B training adapters, and full/pilot decode summaries. H2 write-up: `results/h2_gate_verdict.md`. Lightweight Git snapshots of each finished run are under `results/archive/<run>/<utc-stamp>/`; old snapshots are never overwritten.

## Initial status

H2: `path_local` is not harder than uniform; `tail_range` is a weak signal. Do not train B2–B10 on those families. Official 10-way alignment passed listed-vs-uniform as a hygiene check (159/160), not a novelty result.

Correction (2026-10-23): see `论文对齐与勘误.md`. The B1 below is not a strict paper reproduction (12,014 vs 20,000 QA, val-set k-shot, full-sequence loss, no S2 early stop, eps 1e-8), the gate is project-defined, and the 10-way lists are re-draws with the `process.py` rule. Strict-paper configs: `configs/run_b1_paper_nell23k.sh`, `configs/run_b1_paper_fb15k237.sh`, `configs/run_no_adapter_baseline.sh` (not run yet).

Method gate (project-defined; historical, pre trainer fix): Qwen2.5-7B listed contrast vs our B1 on NELL23K test (4,944). Generation EM 84.91% → 89.12%; closed-set 86.93% → 92.05%. After the trainer fix: B1 84.16% → Random-K 88.61% (seed 2026), but only 83.92% → 84.51% with seed 2027. The 0.5B 96-question smoke still fails (43.8% vs 51.0%). Compute-matched H5 is not done. Details: `汇报_进展与实验结果.md`.

Negative sampling: the 10-way distractors (`process.py` rule) are uniform draws over the 198 relations in our raw files (the paper reports 200). Homologous uniform negatives (experiment H) beat Stage-1 cosine-pool negatives (experiment I, +0.82 pp on the full 9895), and an offline audit shows why — the cosine top-40 pool captures less of the true distractor mass than uniform sampling does. Partial PCA whitening (experiment I2) repairs the degenerate embedding geometry (mean pairwise cosine 0.8776 → −0.0049, effective negatives 39.1/40 → 15.5) but cannot raise the coverage ceiling of a restricted pool. Details: `汇报_进展与实验结果.md` §4.9–4.10.

## Listed vs original GRIP training

Shared Stage 1 uses the `quick01_storage_quick` recipe (MLP LoRA r=4/alpha=8, full `down/up/gate_proj`). Default model is Qwen2.5-0.5B on the aligned relation-prediction split. `run_listed_vs_b1_qwen7b.sh` switches to Qwen2.5-7B, trains on `grip_nell23k_tasks.json` (paper context + summarization + generated QA), and keeps val/test EM on the aligned 10-way split. The 7B recipe on one 24GB 3090 is `batch=1`, `accum=512`. Stage 2 then forks from that adapter:

- `b1`: generation loss only (original GRIP)
- `listed`: generation + InfoNCE over 9 distractors. Default pool is the official 198 train-graph relations, sampled with the `process.py` rule. `LISTED_NEGATIVE_SOURCE=embed_sim` keeps that vocabulary but prefers Stage-1 cosine neighbors. `LISTED_NEGATIVE_SOURCE=qa_vocab` restores the older 370-relation QA-gold pool used by the 20260913 run.

Both Stage 2 arms in these historical runs use the full QA epoch budget (no S2 early stop; the paper stops at loss 0.15). Primary metric is greedy generation exact match.

Server jobs auto-enter a detached tmux session and write mid-run HuggingFace checkpoints (`--save_steps 10`, keep 2). Re-running the same `RUN_DIR` resumes from `trainer_*/checkpoint-*`. `SKIP_TMUX=1` is only for short debug. `FORCE_NEW=1` or `--no_resume` starts a directory/stage from scratch.

When a run finishes, `configs/archive_and_push_results.sh` copies JSON/Markdown summaries (not adapter weights) into a new `results/archive/<run>/<utc-stamp>/` directory and `git push`es that snapshot. Re-running the same experiment writes a second stamp; old rows in `results/archive/INDEX.md` stay. `SKIP_RESULT_ARCHIVE=1` skips the snapshot; `SKIP_RESULT_PUSH=1` keeps it local.

```bash
# smoke: 64 train / 32 val / 64 test, aligned official 10-way
SCALE=smoke bash configs/run_listed_vs_b1.sh

# same recipe on the 512/128/512 pilot split
SCALE=pilot bash configs/run_listed_vs_b1.sh

# same listed-vs-B1 fork on Qwen2.5-7B, trained on grip_nell23k_tasks.json
SCALE=smoke bash configs/run_listed_vs_b1_qwen7b.sh

# retrain listed only, homologous 198 train-graph negatives, reuse 20260913 Stage 1
bash configs/run_listed_train_graph_negatives.sh

# retrain listed only, same 198 vocab, negatives prefer Stage-1 cosine neighbors
bash configs/run_listed_embed_negatives.sh

# same as above but the relation table is first passed through a linear transform
# (default partial PCA whitening); pool/temperature/seed stay unchanged
bash configs/run_listed_whiten_negatives.sh

# offline (no GPU): which transform, if any, makes the negatives useful
python scripts/whiten_relation_embeddings.py --mode pca_whiten --k 197 --alpha 0.5
python scripts/audit_relation_geometry.py --markdown results/relation_geometry_audit.md

# freeze the existing 3253×198 B1 score table as an immutable confusion DB
# (offline; do not rescore). Re-mine with LIMIT=0 only if that JSONL is incomplete.
bash configs/run_freeze_confusion_db.sh

# small-scale live dump of the same scorer: 100 relation QA × 198 relations
# (tmux). Raise LIMIT for a larger slice; use the full launcher for Stage 2.
LIMIT=100 bash configs/run_offline_score_small.sh

# production offline confusion mining (full matchable Stage-2 relation QA)
# Default candidate_batch_size=8 matches Prompt-3 scores in bf16.
LIMIT=0 CANDIDATE_BATCH_SIZE=8 \
  RUN_DIR=results/runs/20260923_offline_confusion_full \
  TMUX_SESSION=offline-confusion-full \
  bash configs/run_offline_score_full.sh

# resume the same RUN_DIR after an interrupt
RESUME=1 LIMIT=0 CANDIDATE_BATCH_SIZE=8 \
  RUN_DIR=results/runs/20260923_offline_confusion_full \
  TMUX_SESSION=offline-confusion-full \
  bash configs/run_offline_score_full.sh

# two-machine QA sharding (merge after both finish)
NUM_SHARDS=2 SHARD_ID=0 LIMIT=0 CANDIDATE_BATCH_SIZE=8 \
  RUN_DIR=results/runs/20260923_offline_confusion_shard0of2 \
  TMUX_SESSION=offline-confusion-s0 \
  bash configs/run_offline_score_full.sh
NUM_SHARDS=2 SHARD_ID=1 LIMIT=0 CANDIDATE_BATCH_SIZE=8 \
  RUN_DIR=results/runs/20260923_offline_confusion_shard1of2 \
  TMUX_SESSION=offline-confusion-s1 \
  bash configs/run_offline_score_full.sh
python scripts/merge_confusion_shards.py \
  results/runs/20260923_offline_confusion_shard0of2 \
  results/runs/20260923_offline_confusion_shard1of2 \
  --output_dir results/runs/20260923_offline_confusion_merged

# CPU-only train-only relabeling of an existing score dump; does not rescore
CODE_DIR=../RecurrentGRIP/v1_1_nell23k_first_2026-08-29/grip-exp
python scripts/relabel_confusion_scores.py \
  --scores results/runs/20260923_offline_confusion_full/candidate_scores.jsonl \
  --raw_dir "$CODE_DIR/data/raw_datasets/nell23k" \
  --output_dir results/runs/20260923_offline_confusion_train_filter \
  --filter_splits train

# audit the relabeled dump; filter_splits is also read from metadata.json
python scripts/audit_confusion_db.py \
  --scores results/runs/20260923_offline_confusion_train_filter/candidate_scores.jsonl \
  --qa_summary results/runs/20260923_offline_confusion_train_filter/qa_summary.jsonl \
  --metadata results/runs/20260923_offline_confusion_train_filter/metadata.json \
  --task_file grip_nell23k_tasks.json \
  --raw_dir "$CODE_DIR/data/raw_datasets/nell23k" \
  --output_dir results/runs/20260923_offline_confusion_train_filter/audit \
  --filter_splits train

# freeze Random-K / Top-K Hard / Coverage-Adaptive K from the train-only dump
# Coverage-Adaptive K uses each QA's negative_mass, not a global K=9.
# The three JSONL manifests are the control-variable lists; do not resample live.
TMUX_SESSION=shared-pool-samplers-20260926 \
  bash configs/run_freeze_shared_pool_samplers.sh

# CPU-wire those frozen lists onto the full paper task file. Does not train.
bash configs/run_wire_shared_pool_samplers.sh

# listed-only Random-K on the full paper task file (experiment-H budget:
# ~12014 QA, accum=512, ~230 steps). Same S1 + frozen B1. Do not train the
# retired 64-QA / 10-step smoke, do not train the 3253-QA matchable-only
# slice, and do not rescore 3253x198.
TMUX_SESSION=shared-pool-random-k-full-20260926 \
  bash configs/run_shared_pool_random_k_full.sh

# freeze truncated Soft-Mix / Calibrated (3 soft draws from Top-9, not the
# full 197-way pool). Writes 20261005_shared_pool_truncated_mixture_samplers
# and refuses to overwrite 20260929_shared_pool_mixture_samplers. CPU-only.
SKIP_TMUX=1 bash configs/run_freeze_mixture_samplers.sh
# listed truncated Soft-Mix then Calibrated. Defaults already point at the
# 20261005 freeze/runs; do not reuse the 20260929 full-pool mixture lists.
TMUX_SESSION=shared-pool-truncated-mixture-full-20261005 \
  bash configs/run_shared_pool_mixture_full.sh

# closed-set 10-way scoring on the five listed adapters. Mixture-full already
# chains this after Calibrated unless SKIP_CLOSED_SET=1. Inference only.
TMUX_SESSION=shared-pool-closed-set-20260929 \
  bash configs/run_shared_pool_closed_set.sh

# CPU-only five-arm comparison (generation + optional closed-set). Safe while
# Soft-Mix / Calibrated are still training; missing arms stay omitted.
SKIP_TMUX=1 bash configs/run_shared_pool_ablation_compare.sh

# CPU-only relation-global confusion vocabulary / matrix (does not overwrite analysis/)
# MIN_SUPPORT filters figures only; relation_pair_statistics.csv stays complete.
MIN_SUPPORT=10 bash configs/run_confusion_vocab.sh

# batch-size benchmark (2 QA, sizes 1/8/16/32)
BENCHMARK=1 LIMIT=2 \
  RUN_DIR=results/runs/20260923_offline_confusion_benchmark \
  TMUX_SESSION=offline-confusion-bench \
  bash configs/run_offline_score_full.sh

# listed-only larger-slice decode; reuse frozen 20260915 B1 predictions
SCALE=pilot bash configs/run_listed_only_decode.sh

# queue that decode behind another GPU job
WAIT_FOR_PATTERN=dpo-full-20260919_000258 \
  SCALE=pilot TMUX_SESSION=expH-pilot-decode \
  RUN_DIR=results/runs/20260919_qwen7b_pilot_listed_only \
  bash configs/run_listed_only_decode.sh

# after that run finishes, rewrite listed-vs-frozen-B1 comparison.json
LISTED_RUN=results/runs/20260918_qwen7b_train_graph_negatives \
  bash configs/compare_listed_to_frozen_b1.sh

# resume the last listed retrain (same RUN_DIR, latest checkpoint)
RESUME_LAST=1 bash configs/run_listed_train_graph_negatives.sh

# resume Stage 2 from a finished Stage-1 adapter (single GPU, sequential)
RUN_DIR=results/runs/<run> RESUME_S1_ADAPTER=$RUN_DIR/s1_adapter \
  SCALE=smoke bash configs/run_listed_vs_b1_qwen7b.sh
```

Or call the trainer directly from the RecurrentGRIP `grip-exp` directory after Stage 1:

```bash
PYTHONPATH=.:../../Hard_Negative_Contrastive_GRIP/src \
  .venv/bin/python ../../Hard_Negative_Contrastive_GRIP/scripts/train_listed_contrastive.py \
  --input_file ../../Hard_Negative_Contrastive_GRIP/data/nell23k/recurrent_relation_prediction.aligned.json \
  --output_dir ../../Hard_Negative_Contrastive_GRIP/results/runs/listed_vs_b1_smoke \
  --stage all
```

`--stage` can be `s1`, then `b1` / `listed` in parallel with `--s1_adapter`, then `compare`.

Full official NELL23K val/test decode on saved 7B adapters (no retraining):

```bash
bash configs/prepare_full_nell23k_eval.sh
bash configs/run_full_decode_eval.sh
```

## Quick checks

From the project directory:

```bash
PYTHONPATH=src pytest -q
python -m compileall -q src tests
python scripts/align_official_nell23k_lists.py --output_file data/nell23k/recurrent_relation_prediction.aligned.json --report_file data/nell23k/official_alignment_report_smoke.json
PYTHONPATH=src python scripts/audit_candidates.py data/nell23k/recurrent_relation_prediction.aligned.json --output_file results_nell23k_audit_aligned.json
```

Re-run the aligned listed-vs-uniform H2 gate from the RecurrentGRIP snapshot `grip-exp` directory:

```bash
PYTHONPATH=. .venv/bin/python ../../Hard_Negative_Contrastive_GRIP/scripts/score_h2_gate.py --recipe storage --control correct --output ../../Hard_Negative_Contrastive_GRIP/results/h2_gate_results_storage_aligned.json
PYTHONPATH=. .venv/bin/python ../../Hard_Negative_Contrastive_GRIP/scripts/score_h2_gate.py --recipe storage --control none --output ../../Hard_Negative_Contrastive_GRIP/results/h2_gate_results_storage_aligned_noadapter.json
```

## Existing code reused

The implementation is designed to sit beside, rather than modify, the existing snapshot:

`GRIP-CU/08_experiments/RecurrentGRIP/v1_1_nell23k_first_2026-08-29/grip-exp`

Relevant interfaces are documented in `IMPLEMENTATION.md`.

</details>
