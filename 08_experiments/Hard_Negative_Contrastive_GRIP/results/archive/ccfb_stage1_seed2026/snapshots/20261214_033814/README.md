# Stage 1 断点记录 · 2026-12-14 03:38 北京时间

> **历史断点，已续跑完成。** 下文记录中断时的状态。完整的 18/18 个模型及教师置换检验见[最终报告](../../REPORT.md)。

[当次统计报告](https://github.com/Bruan01/GRIP-CU/blob/76a6d969dedcb1667f6bdd80509e2fd3042a6a9b/08_experiments/Hard_Negative_Contrastive_GRIP/results/archive/ccfb_stage1_seed2026/REPORT.md) · [模型与文件校验值](progress.json) · [配对检验](https://github.com/Bruan01/GRIP-CU/blob/76a6d969dedcb1667f6bdd80509e2fd3042a6a9b/08_experiments/Hard_Negative_Contrastive_GRIP/results/archive/ccfb_stage1_seed2026/paired.csv)

8 组 B1 与 Soft-Mix 主比较均已完成。Qwen / FB15k-237 的 Top-9 Hard 对照也已完成。唯一中断的任务是同一数据集的 `teacher_shuffled` 闭集打分，已保留 4,306 条连续预测。该对照的 Greedy 统计已完成，闭集指标与相关检验留空。

| 范围 | 已保存 | 计划总数 |
|---|---:|---:|
| 本轮完整推理任务 | 15 | 16 |
| 本轮逐题打分记录，含中断部分 | 107,862 | 113,556 |
| 可用于正式报告的闭集模型，含复用的 2 个模型 | 17 | 18 |
| 主比较 | 8 | 8 |

逐题记录按模型计数。NELL23K 的每个模型保留 4,944 题，正式结果按约定排除 `nell23k:test:4943`，共 4,943 题。重复使用的 Llama / FB15k-237 主测结果不计入本轮新增记录。

## 已完成的主比较

表中为正式测试集的闭集 Top-1 准确率（%），箭头从 B1 指向 Soft-Mix。Macro 等权平均测试集中各关系的正确率。

| 骨干 | 数据集 | Micro | Macro |
|---|---|---:|---:|
| Llama | WN18RR | 45.37 → 76.58 | 37.24 → 63.66 |
| Qwen | WN18RR | 57.21 → 89.31 | 45.08 → 76.23 |
| Llama | NELL23K | 85.47 → 92.86 | 85.03 → 92.31 |
| Qwen | NELL23K | 90.09 → 91.42 | 87.63 → 90.17 |
| Llama | CoDEx-M | 91.24 → 96.23 | 73.25 → 85.21 |
| Qwen | CoDEx-M | 93.56 → 96.34 | 74.48 → 86.37 |
| Llama | FB15k-237 | 49.43 → 91.71 | 60.33 → 84.77 |
| Qwen | FB15k-237 | 69.80 → 94.47 | 72.18 → 90.02 |

## 断点核对

中断文件位于 `results/runs/ccfb_stage1_closed_set_seed2026/qwen/fb15k237/teacher_shuffled/predictions_closed_set.jsonl`。已核对前 4,306 题的 ID、题面、金标、候选顺序及分数。中断时共 5,093,160 字节，剩余 5,694 题。若文件已经续写，应核对已保存前缀的 SHA-256，避免用旧副本覆盖新结果。

`progress.json` 中的 `files` 逐项列出完整、复用和中断文件的字节数与 SHA-256。全量预测在本机另行备份。续跑使用[原推理入口](https://github.com/Bruan01/GRIP-CU/blob/76a6d969dedcb1667f6bdd80509e2fd3042a6a9b/08_experiments/Hard_Negative_Contrastive_GRIP/scripts/ccfb_stage1/README.md)，沿用相同数据、权重与候选顺序。全部 18 个模型通过最终检查后再更新正式报告。
