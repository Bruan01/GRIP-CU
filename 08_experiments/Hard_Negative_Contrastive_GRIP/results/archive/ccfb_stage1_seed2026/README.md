# Stage 1 正式结果 · 2026-12-14

**[阅读完整报告](REPORT.md)**　|　[固定的结果版本 · 7cf67a6](https://github.com/Bruan01/GRIP-CU/blob/7cf67a6a72af1316b56189143e5e1d29d7fe5226/08_experiments/Hard_Negative_Contrastive_GRIP/results/archive/ccfb_stage1_seed2026/REPORT.md)　|　[评测与复核方法](../../../scripts/ccfb_stage1/README.md)

本目录已通过完整性核验，`results.json` 的 `mode` 为 `evidence`。表中含 16 个主模型结果和 2 个 Qwen / FB15k-237 对照。Llama / FB15k-237 复用了已有的两份打分，其余 16 份由本轮推理补齐。

| 文件 | 内容 |
| --- | --- |
| [REPORT.md](REPORT.md) | 正式主表、候选外错答三分拆解、配对比较、NELL23K 备查附表 |
| [models.csv](models.csv) | 各模型 Greedy 与闭集的 Micro、Relation-Macro、错答数和回收率 |
| [paired.csv](paired.csv) | 同解码方式下的模型配对和同一权重下的解码配对，包含 95% 区间与双侧精确 McNemar 检验 |
| [results.json](results.json) | 逐关系计数、错误转移与复核所需的汇总统计 |

## 制表时如何选行

1. **主表**选 `scope=official`。NELL23K 采用对齐数据并排除 `nell23k:test:4943`，共 4,943 题。`scope=nell23k_full` 的 4,944 题仅供备查。
2. **比较模型**时在 `paired.csv` 选 `left=b1`、`right=soft_mix_1`，按 `metric` 区分 `greedy` 和 `candidate_top1`。同一模型两种解码方式的差异单列。
3. **读取单位**时，CSV 的准确率和差值乘 100 后分别为百分数和百分点。差值按原始计数计算，先把两端四舍五入再相减可能相差 0.01 个百分点。
4. **区分统计范围**。区间和检验针对题目级 Micro，p 值未作多重校正。Relation-Macro 差值用于描述关系之间的表现，训练种子固定为 2026。

[补充实验与复用来源](history/README.md) · [已恢复的历史断点](snapshots/README.md) · [实验首页](../../../README.md)
