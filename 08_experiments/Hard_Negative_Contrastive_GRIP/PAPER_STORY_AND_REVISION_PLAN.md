# GRIP-CU 论文故事与修订计划

**2026-12-14 更新 · Stage 1 已完成，下一步为 Stage 2 稿件与图表修订。**

[正式实验报告](results/archive/ccfb_stage1_seed2026/REPORT.md) · [评测与权重清单](scripts/ccfb_stage1/README.md) · [中英文稿件入口](../../11_paper/README.md) · [12 月 13 日原计划](https://github.com/Bruan01/GRIP-CU/blob/0626e0c7d1696bbdc63d62c85cebdfcc90b438aa/08_experiments/Hard_Negative_Contrastive_GRIP/PAPER_STORY_AND_REVISION_PLAN.md)

[正式结果版本 7cf67a6](https://github.com/Bruan01/GRIP-CU/blob/7cf67a6a72af1316b56189143e5e1d29d7fe5226/08_experiments/Hard_Negative_Contrastive_GRIP/results/archive/ccfb_stage1_seed2026/REPORT.md) 包含 8 组 B1 与 Soft-Mix 主比较、Qwen / FB15k-237 的 Top-9 Hard 和教师置换对照。原计划列出的闭集打分、Relation-Macro EM 和候选外错答拆解均已完成。下文第 3 节汇集主测、独立确认集和历史消融，第 4 节记录本次补全结果，第 5 至 6 节安排论文修订。

## 1. 论文要回答的问题

同一组权重在自由生成和候选打分下，能否同样准确地区分关系？一个可复核的切入点是 Llama / FB15k-237。相对本地 B1，Soft-Mix 在自由生成下的关系宏平均下降 8.82 个百分点，在闭集打分下却提高 24.44 个百分点。两种模式对候选外回答的处理不同，读者需要同时看到两组结果。

初稿需要处理三处容易混淆的结论。

1. 区分题目级准确率与关系宏平均。某个数据集的 Micro 提高，仍可能伴随 Macro 下降。关于长尾关系的判断需要频次分组证据。
2. 分开报告候选内混淆与候选外错答。闭集能选对某道题说明解码方式影响结果，单凭这一观察无法推断模型内部概率变化的原因。
3. 将教师选负例与实例加权写成受控比较。Qwen / FB15k-237 的教师置换对照在两种解码方式下得出了方向相反的差值。

## 2. 故事线与研究假设

### 2.1 题目备选

论文可沿用研究问题作为标题，或采用候选名称 **C-GRIP**（Contrastive Tuning for In-Parameter Graph Reasoning）。仓库和现有稿件仍使用 GRIP-CU。原计划的三个候选题目保留如下。

1. **机制发现与方法**
   - EN: *Memorizing Graphs Is Not Discriminating Relations: Candidate-Contrastive Tuning and the Generative Leakage Trade-Off in Parametric Graph Reasoning*
   - CN: 《记住图不等于分清关系：参数内图推理的候选对比微调与生成泄漏权衡》
2. **方法与分析**
   - EN: *Beyond Token-Level SFT in Parametric Graph Memory: Candidate-Contrastive Fine-Tuning, Out-of-List Leakage, and Negative-Selection Regimes*
   - CN: 《超越词元级微调的参数化图记忆：候选对比训练、候选外泄漏与负例选择边界》
3. **极简直击型**
   - EN: *Bridging the Discrimination–Generation Gap in In-Parameter Knowledge Graph Reasoning*
   - CN: 《弥合参数内知识图谱推理中的判别—生成鸿沟》

### 2.2 从研究问题到实验证据

```mermaid
flowchart LR
    A["生成和候选排序是否一致？"] --> B["固定 S1 起点<br/>比较 B1 与 Soft-Mix"]
    B --> C["两种解码 × 八组配对<br/>分别观察 Micro 与 Macro"]
    C --> D["分析候选外错答<br/>核对独立确认集与负例对照"]
```

先定义 GRIP 的 S1 图谱内化和 S2 答案生成训练。B1 使用生成目标，Soft-Mix 在可匹配训练图的关系问题上加入候选对比损失，以长度归一化的续写对数概率给候选打分。方法部分说明训练图过滤、负例采样和损失函数，超参数与选模过程放在实验设置中。

| 假设 | 要检验的问题 | 证据 |
| --- | --- | --- |
| H1 · 候选对比 | 相对 B1，候选内错答是否减少？ | 8 组主比较、独立 S1、强 B1、等训练时间 B1 |
| H2 · 生成与排序 | 自由生成错到候选外时，闭集还能选对多少题？ | 同一权重的解码配对、OOV 三分拆解、独立确认集 |
| H3 · 负例选择 | 改变教师分数或困难负例比例后，两种解码下的排序是否一致？ | Qwen / FB15k-237 教师置换与 Top-9 Hard，对照 NELL23K 的 Greedy 结果 |
| H4 · 实例加权 | 按题分配权重是否优于固定均值或打乱权重？ | WN18RR 固定均值，NELL23K 和 FB15k-237 权重打乱 |

## 3. 主表与补充对照

### 表 A · Greedy 主结果及原论文参照

训练种子固定为 2026。准确率使用百分数，差值使用百分点（pp）。[正式配对表](results/archive/ccfb_stage1_seed2026/paired.csv)使用每题的正确性差异计算增量，p 值为未校正的双侧精确 McNemar 检验结果。检验仅比较同一批题上的本地 B1 与 Soft-Mix。

| 骨干 | 数据集 | 题数 | 论文 GRIP（参照） | 本地 B1 | Soft-Mix | Δ vs B1 (pp) | 候选内错误 B1→SM | 候选外错误 B1→SM | 原始 p |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Qwen2.5-7B | FB15k-237 | 10,000 | 88.75 | 88.96 | **90.36** | +1.40 | 809 → 504 | 295 → 460 | `3.72e-6` |
| Qwen2.5-7B | WN18RR | 3,134 | 64.30* | 55.14 | **88.83** | +33.69 | 1,406 → 324 | 0 → 26 | `9.09e-262` |
| Qwen2.5-7B | NELL23K | 4,943 | 87.74 | 87.78 | **88.35** | +0.57 | 409 → 347 | 195 → 229 | `0.136` |
| Qwen2.5-7B | CoDEx-M | 10,311 | 94.42 | 94.22 | **96.24** | +2.02 | 425 → 300 | 171 → 88 | `3.41e-28` |
| Llama-3.1-8B | FB15k-237 | 10,000 | 77.79 | 83.17 | **84.42** | +1.25 | 1,522 → 508 | 161 → 1,050 | `3.60e-3` |
| Llama-3.1-8B | WN18RR | 3,134 | 63.26* | 42.60 | **73.90** | +31.30 | 1,783 → 736 | 16 → 82 | `1.57e-198` |
| Llama-3.1-8B | NELL23K | 4,943 | 77.40 | 84.73 | **90.09** | +5.36 | 649 → 260 | 106 → 230 | `9.30e-27` |
| Llama-3.1-8B | CoDEx-M | 10,311 | 91.58 | 92.54 | **96.05** | +3.51 | 728 → 330 | 41 → 77 | `1.45e-54` |

星号表示原论文 WN18RR 的五次均值。原论文数值沿用[原计划的表 A](https://github.com/Bruan01/GRIP-CU/blob/0626e0c7d1696bbdc63d62c85cebdfcc90b438aa/08_experiments/Hard_Negative_Contrastive_GRIP/PAPER_STORY_AND_REVISION_PLAN.md)，与本地单种子结果只作描述性对照。Qwen / NELL23K 的 Greedy 差异为 +0.57 pp，95% 配对区间为 [−0.14, +1.29] pp。

额外的 Qwen 测试单独汇报。NELL23K 的 seed2027 为 86.65% → 87.50%，WN18RR 在相同 S1 下的 seed2027 为 51.18% → 86.25%。后者与表 C 采用独立 S1 的对照分开记录。

### 表 B · Llama / FB15k-237 主测试集与独立确认集

| 评测维度 | 主测试集（10,000 题，218 关系）B1 → SM | Δ (pp) | 独立确认集（10,458 题，220 关系）B1 → SM | Δ (pp) |
| --- | --- | ---: | --- | ---: |
| 自由生成 Micro EM | `83.17% → 84.42%` | **+1.25** `[+0.40, +2.10]` | `84.05% → 85.76%` | **+1.71** `[+0.89, +2.51]` |
| **自由生成 Relation-Macro EM** | `77.59% → 68.77%` | **−8.82** | `76.77% → 67.79%` | **−8.98** |
| **闭集候选打分 Micro Top-1** | `49.43% → 91.71%` | **+42.28** `[+41.26, +43.33]` | `49.39% → 92.44%` | **+43.05** `[+42.05, +44.07]` |
| **闭集候选打分 Relation-Macro Top-1** | `60.33% → 84.77%` | **+24.44** | `61.37% → 84.69%` | **+23.32** |
| 自由生成 OOV 错答中金标打分排第 1 | `40/161 (24.8%)` → **`752/1,050 (71.6%)`** | — | `55/191 (28.8%)` → **`701/990 (70.8%)`** | — |

[主测](results/archive/ccfb_stage1_seed2026/REPORT.md)和[确认集](results/archive/ccfb_stage1_seed2026/history/llama_fb15k237_confirmation_results.json)分别统计。原计划中的 MRR 和 Hits@3 使用旧的保守并列规则。当前主测的附加排序指标见 [models.csv](results/archive/ccfb_stage1_seed2026/models.csv)，使用题面顺序打破并列。确认集未按这一口径列出对应排名指标。

### 表 C · 历史消融与补充对照（Greedy）

| 对照编号 | 骨干 / 数据集 | 比较双方（左 → 右） | 左 EM | 右 EM | Δ (pp) | 统计显著性与关键变化 | 比较目的 |
| --- | --- | --- | ---: | ---: | ---: | --- | --- |
| P1·4 | Llama / WN18RR | 强 B1（5 轮/0.15 早停）→ Soft-Mix | 42.72% | 73.90% | **+31.17** | `p=1.46e-210`（1,071 改对 / 94 改错） | 加强 B1 的训练条件（C004） |
| W-S1 | Qwen / WN18RR | 独立 S1（seed2027）B1 → Soft-Mix | 51.08% | 80.12% | **+29.04** | 957 改对 / 47 改错 | 更换独立 S1 起点 |
| T-B1 | Qwen / FB15k-237 | 等 S2 时间预算 B1（354 步选 117）→ Soft-Mix | 89.61% | 90.36% | **+0.75** | `p=0.01105`（462 / 387） | 匹配生成训练时间预算 |
| P2·5a | Qwen / FB15k-237 | Soft-Mix → `teacher_shuffled`（置换 3 教师负例） | 90.36% | **90.84%** | **+0.48** | `p=0.0434`，OOV `460 → 385` | 置换教师分数（C002） |
| P2·5b | Qwen / FB15k-237 | `teacher_shuffled` → `Top-9 Hard` | 90.84% | **92.14%** | **+1.30** | `p=3.12e-7`，OOV `385 → 279` | 改变困难负例比例（C002） |
| T9-N | Qwen / NELL23K | Soft-Mix → `Top-9 Hard` | **88.35%** | 87.60% | −0.75 | OOV `229 → 286` | 比较跨数据集表现 |
| W-Fix | Qwen / WN18RR | `Calibrated λ_q` → 固定均值 `λ=0.5004` | 77.15% | **81.08%** | **+3.92** | `p=6.35e-12`（223 / 100） | 比较同均值的加权策略 |
| W-Shf | Qwen / NELL, FB | `Calibrated λ_q` → 随机打乱权重 | 88.39 / 90.46 | 88.14 / 90.67 | −0.24 / +0.21 | `p=0.162 / 0.277`（均不显著） | 检查权重和样本的对应关系 |

[强 B1 与教师置换](results/archive/ccfb_stage1_seed2026/history/README.md) · [独立 S1](results/archive/ccfb_wn_independent_s1_seed2027_s2seed2026.json) · [等时 B1](results/archive/ccfb_seed2026_fb_time_matched_b1.json) · [Top-9](results/archive/ccfb_seed2026_top9_paired_errors.json) · [固定权重](results/archive/ccfb_seed2026_wn_fixed_lambda_paired_errors.json) · [权重打乱](results/archive/ccfb_seed2026_shuffled_lambda_paired_errors.json)

## 4. Stage 1 已完成的评测

本轮只复用训练好的 LoRA 和已有 Greedy 预测。Llama / FB15k-237 沿用两份主测打分。其余 7 组主比较补算 14 份打分，另完成 Qwen / FB15k-237 的两个对照，合计 18/18。旧断点已恢复，全部结果通过 `verify_archive.py --final` 检查。

- **输入和权重**见[固定清单](scripts/ccfb_stage1/inputs.json)。Qwen / NELL23K 的主表 B1 使用 `ccfb/nell23k/seed2026/b1/b1/adapter`（路径相对 `results/runs/`，Greedy 87.78%）。原计划误列的教师权重为 84.60%，详见[路径勘误](scripts/ccfb_stage1/README.md)。
- **统计范围**以 [`scope=official`](results/archive/ccfb_stage1_seed2026/README.md) 为准。NELL23K 使用对齐后的 4,943 题，4,944 题的全量结果仅供备查。闭集按候选续写的平均词元对数概率排序，并列按题面顺序。题目级配对 bootstrap 重采样 10,000 次，种子为 2026。
- **主比较**中，Greedy 和闭集 Micro 均为 8/8 组提高。按未校正的 0.05 阈值，Greedy 有 7/8 组、闭集有 8/8 组达到显著性。Greedy Relation-Macro 有 6/8 组提高，下降的两组均为 FB15k-237。闭集 Relation-Macro 则全部提高，Macro 仅作描述性比较。
- **候选外错答**在 7/8 组增加。Llama / FB15k-237 的 Soft-Mix 有 1,050 次候选外错答，其中其他规范关系 470 次，未映射文本 579 次，空抽取 1 次。对这些题使用闭集打分能答对 752 题。独立确认集对应为 701/990。
- **教师对照**中，Qwen / FB15k-237 的 Greedy Micro 以 Top-9 Hard 最高。按闭集 Micro，Soft-Mix 比教师置换高 1.28 pp（p = 3.229e−9），比 Top-9 Hard 高 0.35 pp（p = 0.071）。后一差异未达到 0.05 显著性水平。推论需限定到所测骨干、数据集和解码方式。

[完整 8 组对照、错误拆解与配对检验](results/archive/ccfb_stage1_seed2026/REPORT.md) · [按关系统计与错误转移](results/archive/ccfb_stage1_seed2026/results.json)

## 5. Stage 2 中英文稿与图表修订方案

以下为待写入[稿件分支](https://github.com/Bruan01/GRIP-CU/tree/codex/grip-cu-manuscript/manuscript)的方案。现有草稿、正式实验结果和本节建议分别维护。

### 5.1 英文摘要工作稿

> We study whether improvements in free-form relation prediction carry over to ranking a fixed list of candidate relations. We compare generation-only fine-tuning (B1) with candidate-contrastive fine-tuning (Soft-Mix) across two language model families and four knowledge graphs. At a fixed training seed, Soft-Mix improves micro accuracy in all eight matched comparisons under both greedy generation and closed-set scoring. The improvements depend on how we aggregate errors. On FB15k-237, both backbones show lower relation-macro accuracy under greedy generation and higher relation-macro accuracy under closed-set scoring. For Llama-3.1-8B, these changes are −8.82 and +24.44 percentage points, respectively. Of the 1,050 questions for which Soft-Mix generates an answer outside the candidate list, the same model ranks the gold relation first on 752. A separate set of 10,458 questions shows a similar pattern. On Qwen / FB15k-237, the relative performance of teacher-guided and shuffled negatives also changes with decoding. These results motivate reporting both generation and ranking metrics when evaluating relation prediction with a known candidate set.

### 5.2 引言与贡献

1. 从给定候选的关系预测任务出发，说明为什么需要比较自由生成与闭集排名。交代两个骨干、四个数据集和同条件 B1。
2. 用主测与确认集说明 Micro、Relation-Macro 和候选外错答提供的不同信息，展示相同权重在两种评测下的差异。
3. 将教师选负例、负例比例和按题加权放在各自的对照范围内讨论。明确单种子结果、局部消融和跨设置结论的区别。

### 5.3 逐节修改清单

| 章节 | 修订与验收 |
| --- | --- |
| Introduction | 给出任务、研究问题与可核验贡献。首处定义 B1、Soft-Mix、Greedy 和闭集打分 |
| Related Work | 核对[原计划列出的文献线索](https://github.com/Bruan01/GRIP-CU/blob/0626e0c7d1696bbdc63d62c85cebdfcc90b438aa/08_experiments/Hard_Negative_Contrastive_GRIP/PAPER_STORY_AND_REVISION_PLAN.md)，包括 Dua 等的序列级候选对比与似然偏移研究。引用前逐篇确认其任务与适用范围 |
| Method | 保留原稿公式（1）至（4）的符号对应关系，解释负例池、长度归一化续写概率、对比损失与权重。将训练设置放入实验节 |
| Experiments | 表 1 列 Greedy 与原论文口径差异。表 2 纳入全部 8 组双解码 Micro 与 Macro。单列确认集、强 B1、等时 B1、独立 S1 和补充种子 |
| Analysis | 展示候选内外错误转移、三类 OOV、教师置换与 Top-9 对照。说明哪些结论只适用于特定解码方式 |
| Cost and Limitations | 区分训练、教师打分、推理成本，说明候选列表可用性、单种子和多重比较限制 |
| 图 1–4 | 图 1 给出生成错到候选外但闭集选对的同题示例。图 2 对齐方法符号。图 3 并列两种解码的 Macro 差值。图 4 补充教师置换与 Top-9 的成本及效果 |

## 6. 定稿进度与验收

| 阶段 | 状态 | 交付与验收 |
| --- | --- | --- |
| Stage 1 · 闭集推理与统计 | **已完成 · 2026-12-14** | [8/8 组主比较、18/18 个模型](results/archive/ccfb_stage1_seed2026/REPORT.md)，[完整性核验](scripts/ccfb_stage1/README.md)通过 |
| Stage 2 · 中英文稿与图表 | **下一步** | 同步修订 `GRIP-CU.tex` 和 `GRIP-CU_中文版.tex`，按第 5 节更新图表。记录稿件所用的结果提交号 |
| Stage 3 · 审计 | 待 Stage 2 完成 | 对照正式数据逐项复核中英文稿、引用、图表、匿名化和复现说明，回查 C001–C004 |
| Stage 4 · 投稿准备 | 待审计 | 选定目标会议，核对投稿要求，生成投稿 PDF 和复现材料包 |

[原 10 天排期与备选会议](https://github.com/Bruan01/GRIP-CU/blob/0626e0c7d1696bbdc63d62c85cebdfcc90b438aa/08_experiments/Hard_Negative_Contrastive_GRIP/PAPER_STORY_AND_REVISION_PLAN.md)保留作规划参考。磁盘清理属于单独的运维事项，旧清单中的空间估算和文件路径需按实际情况重新核对。

## 7. 与学位论文及 TG-Plan 的衔接

学位论文第三章可围绕参数内图推理，比较关系生成与候选排序。第四章可围绕工具依赖规划，比较单步合法性与跨步骤的一致性。两章都可以分别呈现端到端表现和局部决策的诊断结果。这里仅保留写作安排，TG-Plan 的实验与进度由该项目单独记录。
