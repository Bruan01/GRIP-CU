# GRIP-CU · 知识图谱关系预测

**[Stage 1 正式报告 · 2026-12-14](08_experiments/Hard_Negative_Contrastive_GRIP/results/archive/ccfb_stage1_seed2026/REPORT.md)**　|　[研究进度与版本记录](RESEARCH_STATUS.md)　|　[论文修订计划](08_experiments/Hard_Negative_Contrastive_GRIP/PAPER_STORY_AND_REVISION_PLAN.md)

本分支研究候选对比微调如何影响关系预测。我们在同一批题上比较本地生成基线 B1 与 Soft-Mix，并分别用自由生成（Greedy）和闭集候选打分（Closed-Set）评估每组权重。

**Stage 1 已完成。** Qwen2.5-7B-Instruct 和 Llama-3.1-8B-Instruct 在 WN18RR、NELL23K、CoDEx-M、FB15k-237 上的 **8 组主比较**均已齐备。加上 Qwen / FB15k-237 的 Top-9 Hard 与教师置换对照，共 **18 组模型结果**。分支名中的 `20260904` 是历史命名，结果日期以报告版本为准。

**[外部基线补实验 · 2026-12-16（进行中）](08_experiments/Hard_Negative_Contrastive_GRIP/results/archive/ccfb_external_seed2026/README.md)**　已核验四个数据集的简单对照，以及 NELL23K 的两组图嵌入复算。

## 从这里开始

| 想了解什么 | 入口 |
| --- | --- |
| 引用实验数字 | [正式主表与附表](08_experiments/Hard_Negative_Contrastive_GRIP/results/archive/ccfb_stage1_seed2026/REPORT.md) · [逐模型 CSV](08_experiments/Hard_Negative_Contrastive_GRIP/results/archive/ccfb_stage1_seed2026/models.csv) · [配对检验 CSV](08_experiments/Hard_Negative_Contrastive_GRIP/results/archive/ccfb_stage1_seed2026/paired.csv) |
| 核对统计与复现 | [评测协议及权重来源](08_experiments/Hard_Negative_Contrastive_GRIP/scripts/ccfb_stage1/README.md) · [逐关系计数与错误转移](08_experiments/Hard_Negative_Contrastive_GRIP/results/archive/ccfb_stage1_seed2026/results.json) |
| 了解下一步 | [Stage 2 中英文稿与图表修订](08_experiments/Hard_Negative_Contrastive_GRIP/PAPER_STORY_AND_REVISION_PLAN.md) · [论文草稿入口](11_paper/README.md) |
| 追溯早期实验 | [实验目录](08_experiments/Hard_Negative_Contrastive_GRIP/README.md) · [历史版本与断点](RESEARCH_STATUS.md) |

## 如何解读

在固定训练种子 2026 下，两种解码方式的 Micro EM 都在 8 组比较中高于本地 B1。Greedy 下，Qwen / NELL23K 的差异未达到 0.05 显著性水平。两种骨干在 FB15k-237 上的 Greedy Relation-Macro EM 均下降，闭集下则均上升。报告给出的检验针对同一批题目，跨种子稳定性仍需单独评估。

在仓库根目录用 Python 3.9+ 即可核对归档，无需 GPU 或权重。

```bash
python3 -B 08_experiments/Hard_Negative_Contrastive_GRIP/scripts/ccfb_stage1/verify_archive.py --final
```

[正式结果固定版本 · 7cf67a6](https://github.com/Bruan01/GRIP-CU/blob/7cf67a6a72af1316b56189143e5e1d29d7fe5226/08_experiments/Hard_Negative_Contrastive_GRIP/results/archive/ccfb_stage1_seed2026/REPORT.md) 可用于引用。早期 RecurrentGRIP 试验、首轮单数据集报告和中断快照保留在原路径，供追溯。
