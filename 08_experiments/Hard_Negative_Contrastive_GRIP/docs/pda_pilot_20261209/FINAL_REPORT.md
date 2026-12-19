# PDA 首分歧前缀对齐试点：Stage 1 收尾报告

**结论：Stage 1 `NO_GO`。** 四组 seed=2026、32 步实验均在固定 10,000 条验证集上完成；没有实验同时达到预先声明的 Direct 与 Trie/Rerank 门槛。按停止阀门，没有启动 Stage 2 三种子训练，也没有读取测试集。

## Step 0：数据、token 边界与损失核验

- FB15K237-2 的两份训练任务各有 12,136 条 QA。3,109 条候选资格关系题的训练 prompt **没有**列出 10 个候选，也没有明确选项标记；因此不解析 `in_prompt_negs`，训练负例使用各基座冻结的 Full 候选库 `B(q)`（每题 9 个负例）。其余 9,027 条为 8,214 条实体/其他生成题、432 条是/否生成题、381 条 gold 不在 233 类训练关系词表内的关系题；这些样本不加候选损失，保留原 `L_gen`。
- 使用生产 tokenizer 初始化、`ListedQADataset` 与 collator 对齐检查：Qwen 与 Llama 各抽检 200 条，目标 token 与 `labels != -100` 均为 **0 mismatch**。全量候选对核验覆盖每基座 3,109 题 × 9 负例 = 27,981 对，全部有唯一首分歧；金标位置均在有效 label 范围，因果预测位置使用 `logits[pos - 1]`，无 shift 越界或屏蔽错误。
- 全量负例首分歧位置（target-slice 的 `t`，包含 `<answer>` 起始 token）：

  | 基座 | t=2 | t=3 | t=4 | t=5–8 | 首个 relation-content token 对齐比例 |
  |---|---:|---:|---:|---:|---:|
  | Qwen | 18,682 (66.77%) | 8,861 (31.67%) | 331 (1.18%) | 107 (0.38%) | 12,207 (43.63%) |
  | Llama | 18,424 (65.84%) | 9,048 (32.34%) | 388 (1.39%) | 121 (0.43%) | 12,473 (44.58%) |

- 已实现 `L_branch`，从计算 `L_gen` 的同一次前向取 shifted logits；PDA-Zero 不计算序列候选损失。按任务要求的手工 token 序列、去重分支、梯度局部性和单次前向用例已写入测试文件；实现阶段的测试记录为 19 项通过。实现与数据审计见 [`losses.py`](../../src/hard_negative_grip/losses.py)、[`listed_training.py`](../../src/hard_negative_grip/listed_training.py)、[`test_prefix_divergence.py`](../../tests/test_prefix_divergence.py) 和 [`step1_target_dataset_audit.json`](step1_target_dataset_audit.json)。

## Stage 1：验证集结果

以下均为 validation、n=10,000、seed=2026。`in_list` 按 Direct/Trie/Rerank 顺序列出；训练时间取每个 arm 的训练结果记录。

| 基座 | 方法 | Direct EM | Trie EM | Rerank H@1 | MRR | H@3 | Gold Margin | in_list D/T/R | 训练墙钟（秒） |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Llama-3.1-8B | PDA-Zero | 71.72% | 81.04% | 89.22% | 93.63% | 97.78% | 0.30203 | 77.41 / 100 / 100% | 7,130.0 |
| Llama-3.1-8B | PDA-Joint | 72.16% | 90.16% | 94.54% | 96.85% | 99.12% | 0.63987 | 73.50 / 100 / 100% | 11,027.7 |
| Qwen2.5-7B | PDA-Zero | 79.31% | 94.35% | 96.54% | 98.03% | 99.53% | 0.62330 | 80.72 / 100 / 100% | 6,902.4 |
| Qwen2.5-7B | PDA-Joint | 81.31% | 93.29% | 95.96% | 97.79% | 99.60% | 0.78042 | 83.53 / 100 / 100% | 9,332.7 |

**门槛判定：**

- Llama PDA-Joint 的 Trie EM 达到 90.16%，Rerank H@1 达到 94.54%，但 Direct EM 只有 72.16%，未达到 80.0%；PDA-Zero 也未过 Llama 联合门槛。
- Qwen PDA-Zero 的 Trie EM/H@1 为 94.35%/96.54%，PDA-Joint 为 93.29%/95.96%，均过相应 Trie 与 Rerank 门槛；但 Direct EM 分别为 79.31%/81.31%，低于 90.5%。因此两种方法均未通过完整门槛。
- 断层 `Rerank H@1 − Trie EM`：Llama Zero/Joint 为 8.18/4.38 pp，Qwen Zero/Joint 为 2.19/2.67 pp。PDA 提高了受约束解码表现，Qwen 的候选排序也较高，但当前 Direct 表现仍未达到验收目标。单种子结果不作显著性结论。

## 20 条验证错例复核

复核对象是 Qwen PDA-Zero（本轮最高 Trie EM），从 Direct 错或 Trie 错的验证题中按顺序等距抽取 20 条。20 条 Direct 都错，其中 Trie/Rerank 各有 17 条正确、3 条错误。

对每条预测重新按完整上下文构造 `<answer>关系</answer>+EOS` token 序列，并将完全匹配金标的样本记作“无分歧”后，错例首分歧为：

| 输出 | 错例数 | t=2 | t=3 | t=4 | t=8 | 无分歧/正确 |
|---|---:|---:|---:|---:|---:|---:|
| Direct | 20 | 7 | 5 | 6 | 2 | 0 |
| Trie | 3 | 2 | 1 | 0 | 0 | 17 |
| Rerank | 3 | 2 | 1 | 0 | 0 | 17 |

因此，PDA-Zero 的 Direct 错例中 7/20 首分歧仍在 `t=2`，13/20 在后续 token；Trie 剩余 3 个错例中 2 个在 `t=2`、1 个在 `t=3`。这组等距样本是描述性诊断，不是总体误差比例估计。

**修正说明：** runner 初版 `stage1_error_analysis_20.json` 把 Trie/Rerank 完全正确、无 token 分歧的 17 条样本记成了目标序列长度，导致其 `first_divergence_t` 直方图不能用于判断错例位置。按正确口径重算的逐例数据为 [`stage1_error_analysis_20_corrected.json`](stage1_error_analysis_20_corrected.json)。末批次记录的 generation loss 为 0.18344、branch loss 为 0.00141；这两个单批次值缺少配对 Gen-only loss/验证集 token loss 曲线，不能单独证明或排除 `L_gen` 退化。全量 Direct EM 与 20 条 Direct 错例说明自由解码仍是失败模式，但归因需要后续受控对照。

## 契约、adapter 与重启记录

- Contract SHA-256：`0c9bb3e5a43a2954d73212be1d54c26a4d2fb426426ac5df0df33f3dd42e6f6f`；四个 arm 与恢复运行均一致。
- Validation cohort SHA-256：`bac359a9ffbee5cff7f1fba99ae930057441d7a62c2c5e226340f536777a2324`。测试集未载入。
- 四个训练 arm 都保存了 step 4、8、12、16、20、24、28、32 checkpoint。
- Qwen PDA-Joint 第一次尝试在 checkpoint-8 后遇到 CUDA illegal memory access。契约未变，第二次从 `checkpoint-8` 自动恢复并完成 step 32；最终 adapter SHA-256 为 `7964499ab7739756ab0bdd3d2ba2048bb62b615de822126a2d62f50c2c9a36f2`。
- Qwen PDA-Joint Rerank 首次评测在 10,000 条中写到 4,750 条后进程中断且无 traceback。确认 adapter 与验证集身份一致后，从部分预测续跑，最终 10,000/10,000 完成；contract 未变。未重训或重写任何归档基线、候选库或历史产物。
- 运行环境为 `/home/kieran/miniconda3/envs/guardenv/bin/python`，Python 3.10.19、Torch 2.13.0、Transformers 5.20.1；运行时记录见 pilot `results/pda_pilot_20261209/runtime.json`。

| Arm | 新 adapter（相对仓库根目录） | Adapter SHA-256 |
|---|---|---|
| Llama PDA-Zero | `08_experiments/Hard_Negative_Contrastive_GRIP/results/pda_pilot_20261209/arms/llama_pda_zero_seed2026/listed/adapter` | `49ff2725d9da7bf4d281e1acff58bf359a0d035bc9ebf30661c0ba71d1eba5db` |
| Llama PDA-Joint | `08_experiments/Hard_Negative_Contrastive_GRIP/results/pda_pilot_20261209/arms/llama_pda_joint_seed2026/listed/adapter` | `2ce497b01da98cdd8ad9f96b5970d6b84d2cd690733087e50a92cbaa9d49d4e9` |
| Qwen PDA-Zero | `08_experiments/Hard_Negative_Contrastive_GRIP/results/pda_pilot_20261209/arms/qwen_pda_zero_seed2026/listed/adapter` | `100f668af1b699c9434abb08ed8e492ce72d7b7458881c9c280b42f701e2c157` |
| Qwen PDA-Joint | `08_experiments/Hard_Negative_Contrastive_GRIP/results/pda_pilot_20261209/arms/qwen_pda_joint_seed2026/listed/adapter` | `7964499ab7739756ab0bdd3d2ba2048bb62b615de822126a2d62f50c2c9a36f2` |

Stage 1 机器可读对照、gate 与原始 20 例分别保存在 `08_experiments/Hard_Negative_Contrastive_GRIP/results/pda_pilot_20261209/`。本报告、Step 0 审计和修正后的逐例诊断在 `docs/pda_pilot_20261209/`。
