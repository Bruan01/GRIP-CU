# 研究进度与版本记录

**[正式实验结果 · 2026-12-14](08_experiments/Hard_Negative_Contrastive_GRIP/results/archive/ccfb_stage1_seed2026/REPORT.md)**　|　[当前修订计划](08_experiments/Hard_Negative_Contrastive_GRIP/PAPER_STORY_AND_REVISION_PLAN.md)　|　[论文草稿与版本说明](11_paper/README.md)

本分支 `recurrentgrip-nell23k-20260904` 的主线是候选对比微调与关系预测。**修订计划的 Stage 1 已完成，正在补做同题外部基线，供 Stage 2 稿件与图表修订使用。** 这里的 Stage 1 指补充评测阶段，训练文档里的 S1 指图谱内化阶段。

## 哪个版本可以引用

| 版本 | 范围 | 使用方式 |
| --- | --- | --- |
| 2026-12-16 · [外部对照进展](08_experiments/Hard_Negative_Contrastive_GRIP/results/archive/ccfb_external_seed2026/README.md) | 4 个数据集的题面与频次对照，NELL23K 的 ComplEx 与 RotatE 复算 | 阶段性点估计，逐题配对检验待补。Stage 1 主表维持原版 |
| **2026-12-14 · [7cf67a6](https://github.com/Bruan01/GRIP-CU/blob/7cf67a6a72af1316b56189143e5e1d29d7fe5226/08_experiments/Hard_Negative_Contrastive_GRIP/results/archive/ccfb_stage1_seed2026/REPORT.md)** | 正式结果，8/8 组主比较、18/18 个模型，含两个额外对照 | 对外引用和制表以这个版本为准。后续导航修改不影响统计值 |
| 2026-12-14 · [中断记录](08_experiments/Hard_Negative_Contrastive_GRIP/results/archive/ccfb_stage1_seed2026/snapshots/20261214_033814/README.md) | 当时已完成 17/18 个模型，教师置换对照已保存 4,306 题 | 已续跑完成。断点中的空值和剩余量仅代表当时进度 |
| 2026-12-13 · [原始计划](https://github.com/Bruan01/GRIP-CU/blob/0626e0c7d1696bbdc63d62c85cebdfcc90b438aa/08_experiments/Hard_Negative_Contrastive_GRIP/PAPER_STORY_AND_REVISION_PLAN.md) | 设计阶段的待办与候选路径 | 查阅设计沿革。实际权重以[输入清单](08_experiments/Hard_Negative_Contrastive_GRIP/scripts/ccfb_stage1/inputs.json)为准 |
| 2026-11 至 12 月 · [补充实验](08_experiments/Hard_Negative_Contrastive_GRIP/results/archive/ccfb_stage1_seed2026/history/README.md) | 独立确认集、强基线、生成审计及教师置换等 | 按各自协议引用，确认集不计入正式主表 |
| 2026-10 至 11 月 · [首轮结果](08_experiments/Hard_Negative_Contrastive_GRIP/RESULTS_20261030.md) · [CCF B 冲刺计划](08_experiments/Hard_Negative_Contrastive_GRIP/CCFB_冲刺计划.md) | 验证集选模、四数据集迁移、旧排期与消融设计 | 追溯选模和实验设计 |
| 2026-08 至 09 月 · [RecurrentGRIP 试验](https://github.com/Bruan01/GRIP-CU/blob/7cf67a6a72af1316b56189143e5e1d29d7fe5226/RESEARCH_STATUS.md) · [H2 诊断](08_experiments/Hard_Negative_Contrastive_GRIP/REPORT.md) | 递归深度试验、结构负例筛查 | 早期研究记录 |

## 引用与复核

- 从[正式结果目录](08_experiments/Hard_Negative_Contrastive_GRIP/results/archive/ccfb_stage1_seed2026/README.md)选择数据。主表筛选 `scope=official`，NELL23K 使用对齐后的 4,943 题。全量 4,944 题仅用于附表。
- 主比较固定为同骨干、同数据集的 B1 → Soft-Mix。表中的统计检验针对本地配对预测，原论文报告值仅供外部参照。
- [复核说明](08_experiments/Hard_Negative_Contrastive_GRIP/scripts/ccfb_stage1/README.md)列出输入文件、解码细节、Qwen / NELL23K 基线的路径勘误和无 GPU 验证方法。
- [稿件分支](https://github.com/Bruan01/GRIP-CU/tree/codex/grip-cu-manuscript/manuscript)单独维护中英文 LaTeX 草稿。引用本轮数据时请核对上方正式结果版本。

## 早期项目资料

[原仓库目录说明](https://github.com/Bruan01/GRIP-CU/blob/7cf67a6a72af1316b56189143e5e1d29d7fe5226/README.md) · [研究问题](01_problem/problem_statement.md) · [方法设计](07_method_versions/v1_first_core_idea/recurrentgrip_design.md) · [早期试验计划](08_experiments/PILOT_PLAN.md) · [原始基线](13_base_method/)
