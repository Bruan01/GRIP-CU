# Experiments

## Experimental setup

We evaluate relation prediction on FB15k-237, WN18RR, NELL23K, and CoDEx-M. The model receives two entities and a list of candidate relations, then generates the relation label. We follow the GRIP evaluation procedure for answer extraction and normalization and report exact match (EM) under greedy generation with a limit of 1,000 new tokens. The two arms of each comparison use the same questions, candidate order, and accepted answers. The NELL23K main evaluation follows the GRIP loader and scores 4,943 test questions. [GRIP, §5.1 and Appendix B.1](https://arxiv.org/html/2511.07457v2), [FB15k-237](https://aclanthology.org/W15-4007/), [WN18RR](https://ojs.aaai.org/index.php/AAAI/article/view/11573), [CoDEx-M](https://aclanthology.org/2020.emnlp-main.669/)

We compare two second-stage fine-tuning objectives on Qwen2.5-7B-Instruct and Llama-3.1-8B-Instruct. The generation-only baseline, B1, learns from the target answer tokens. Soft-Mix adds a candidate contrastive loss to the same generation objective. For each eligible training question, it draws up to nine negatives from a pool filtered against the training graph. The target allocation is six uniform negatives and three negatives guided by a mixture over the teacher's nine highest-scoring negatives. The mixing coefficient is 0.33, with contrastive temperature and loss weight both set to 1 in the main setting.

Within each dataset and backbone, B1 and Soft-Mix start from the same first-stage (S1) adapter and optimizer state and train for three second-stage (S2) epochs, corresponding to 117 optimizer steps. We set LoRA rank and alpha to (24, 48) on FB15k-237 and WN18RR and to (4, 8) on NELL23K and CoDEx-M. The Llama experiments retain the structured training questions originally generated with Qwen, tokenize them with Llama, and train the S1 adapter, B1 teacher, and Soft-Mix model on the Llama backbone. Qwen's NELL23K sampler uses a teacher from an earlier B1 run, and the matched three-epoch Qwen B1 provides the local test reference in Table 1.

We select the Qwen main setting by validation performance during development. The Llama experiments reuse this setting and evaluate the third-epoch endpoint. The earlier development campaign also compared alternative Qwen configurations on the test sets.

## Main comparison

Table 1 compares Soft-Mix with the matched local B1 for each backbone and dataset. The paper's GRIP scores provide an external reference. The external WN18RR values are five-run averages, and the local rows use seed 2026. Training and candidate construction differ from the original GRIP experiments, so the local paired difference is our measure of the effect of adding the contrastive objective and sampler. [GRIP, Tables 2–3 and §5.2](https://arxiv.org/html/2511.07457v2)

**Table 1.** Test EM (%) for the fixed three-epoch comparison. Δ is Soft-Mix minus local B1 in percentage points (pp). GRIP denotes the reported reference for the same backbone family.

| Backbone | Dataset | Test questions | GRIP | Local B1 | Soft-Mix | Δ (pp) |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| Qwen | FB15k-237 | 10,000 | 88.75 | 88.96 | **90.36** | +1.40 |
| Qwen | WN18RR | 3,134 | 64.30 | 55.14 | **88.83** | +33.69 |
| Qwen | NELL23K | 4,943 | 87.74 | 87.78 | **88.35** | +0.57 |
| Qwen | CoDEx-M | 10,311 | 94.42 | 94.22 | **96.24** | +2.02 |
| Llama | FB15k-237 | 10,000 | 77.79 | 83.17 | **84.42** | +1.25 |
| Llama | WN18RR | 3,134 | 63.26 | 42.60 | **73.90** | +31.30 |
| Llama | NELL23K | 4,943 | 77.40 | 84.73 | **90.09** | +5.36 |
| Llama | CoDEx-M | 10,311 | 91.58 | 92.54 | **96.05** | +3.51 |

Soft-Mix increases EM on all eight fixed pairs. WN18RR produces the largest paired gain on both backbones, where local B1 also falls below the respective GRIP reference. Qwen on NELL23K has the smallest gain. It corrects 178 B1 errors and reverses 150 B1 successes, yielding +0.57 pp with a 95% paired question interval of [−0.14, +1.29] pp and an exact McNemar p-value of 0.136. For the four Llama pairs, exact McNemar p-values remain below 0.004 after Holm correction. The intervals in Figure 2 condition on the trained model pairs. They come from 10,000 paired bootstrap draws of test questions. The Qwen intervals were computed retrospectively.

**Figure 2.** [Matched test EM gains](../figures/GRIP-CU_fig2_paired_gain.pdf). Panel (a) shows all eight Soft-Mix minus B1 differences on one scale. Panel (b) magnifies the region around zero. Whiskers and the numerical column report 95% bootstrap intervals over paired test questions.

## Sampling, weighting, and initialization

We replace the Soft-Mix sampler with the teacher's top nine valid negatives at the same candidate count and fixed loss weight. This improves Qwen on FB15k-237 by 1.78 pp and lowers EM on NELL23K by 0.75 pp. On FB15k-237, the number of wrong answers outside the candidate list drops from 460 to 279 with this substitution. The effect of choosing hard negatives thus varies across the two datasets.

The weight controls keep the negative identities fixed. On WN18RR, replacing the question-specific Calibrated weights with their mean increases EM by 3.92 pp. The 79 explicitly zero-weight examples retain weight zero. On NELL23K and FB15k-237, shuffling the calibrated weights within each dataset gives small changes of opposing signs. These comparisons provide mixed evidence about the benefit of assigning weights to specific questions.

**Table 2.** Qwen controls. Δ denotes the right-hand result minus the left-hand result. The final row changes the shared S1 initialization and builds a new B1 teacher and sampler from that start.

| Dataset | Comparison | Left EM (%) | Right EM (%) | Δ (pp) |
| --- | --- | ---: | ---: | ---: |
| FB15k-237 | Soft-Mix → Top-9 Hard | 90.36 | 92.14 | +1.78 |
| NELL23K | Soft-Mix → Top-9 Hard | 88.35 | 87.60 | −0.75 |
| WN18RR | Calibrated → fixed mean weight | 77.15 | 81.08 | +3.92 |
| NELL23K | Calibrated → shuffled weights | 88.39 | 88.14 | −0.24 |
| FB15k-237 | Calibrated → shuffled weights | 90.46 | 90.67 | +0.21 |
| WN18RR | B1 → Soft-Mix, independent S1 | 51.08 | 80.12 | +29.04 |

The independent WN18RR initialization keeps the S2 and sampler seeds fixed while retraining the teacher and regenerating the negative lists. The Soft-Mix gain stays positive at +29.04 pp, with Soft-Mix EM 8.71 pp below the original initialization. A separate S2 seed with the original initialization gives 87.50% on NELL23K, below the 87.74% GRIP reference despite a positive paired gain of 0.85 pp.

## Error transitions and training relation frequency

We classify each parsed prediction as correct, wrong within the item-specific candidate list, or wrong outside it. In-list errors fall in all eight comparisons, while out-of-list errors rise in seven. The Llama FB15k-237 comparison illustrates the offset. Soft-Mix fixes 899 errors that B1 made within the list. It also moves 640 previously correct answers outside the list and moves 324 in-list errors outside it. These transitions help account for a net increase of 125 correct answers even though the total number of in-list errors falls by 1,014.

We also group relations by their training-graph triple counts, using the one-third and two-thirds quantiles of the relation-level counts within each dataset, with tied counts kept together. On Llama FB15k-237, question-weighted EM changes by −9.90 pp in the low-frequency group (414 questions), −8.44 pp in the middle group (1,090), and +3.04 pp in the high-frequency group (8,496). The high-frequency group contributes a net 258 correct answers. The low and middle groups lose a combined 133 correct answers. Equal weighting of relations yields a −1.81 pp change even within the high-frequency group. These exploratory results locate the overall gain in the performance of particular common relations.

On WN18RR, hypernym and derivationally related form alone account for 819 of Qwen's 1,056 net corrections and 758 of Llama's 981. Both relations have broad test support, with 2,325 of 3,134 test questions between them. WN18RR provides eleven candidate relations, so the nine-negative setting can cover most of the valid pool. The large EM increases measure the effect of the full contrastive recipe on that candidate structure.

**Figure 3.** [Error transitions and relation frequency](../figures/GRIP-CU_fig3_error_analysis.pdf). Panel (a) shows changes in candidate error rates. Each cell in panel (b) gives a Llama FB15k-237 transition count and its percentage of the B1 row. Shading follows that percentage. Panel (c) shows question-weighted gain by training relation frequency on FB15k-237. Panel (d) shows net additional correct answers for selected WN18RR relations. The paired error analysis (`GRIP-CU_逐题误差与关系分析.md`) gives the grouping thresholds, relation-level counts, and examples selected by test ID within each transition type.

## Training cost

The S2 trainer times in Table 3 are measured on an RTX 3090. At three epochs, Soft-Mix uses 2.73–3.03 times the S2 training time of its paired B1 run. Teacher scoring is an additional stage, taking 0.31–7.67 hours across the eight runs. The full results table (`GRIP-CU_论文成绩总表.md`) lists shared S1, teacher scoring, and S2 separately.

**Table 3.** S2 training time in hours at the fixed three-epoch endpoint.

| Dataset | Qwen B1 | Qwen Soft-Mix | Llama B1 | Llama Soft-Mix |
| --- | ---: | ---: | ---: | ---: |
| FB15k-237 | 1.74 | 5.27 | 2.13 | 6.26 |
| WN18RR | 1.86 | 5.26 | 2.21 | 6.32 |
| NELL23K | 1.81 | 5.02 | 1.97 | 5.80 |
| CoDEx-M | 1.80 | 4.92 | 2.09 | 5.87 |

For Qwen on FB15k-237, an additional B1 run spends 18,928.4 seconds within the Soft-Mix S2 budget of 18,958.2 seconds and completes 354 steps. Validation EM selects step 117 from the checkpoints at steps 117, 234, and 354. That selected model reaches 89.61% test EM, compared with 90.36% for Soft-Mix. The resulting +0.75 pp difference is specific to this S2 allocation and validation selection. The budget measures the S2 training loop and checkpoint writes.

**Figure 4.** [Accuracy and training time](../figures/GRIP-CU_fig4_accuracy_cost.pdf). Panel (a) links the matched three-epoch S2 times. Panel (b) compares the two FB15k-237 Qwen B1 runs with Soft-Mix. The budget B1 point uses time through step 354 and the test EM of the validation-selected checkpoint at step 117. The S2 budget excludes teacher scoring.
