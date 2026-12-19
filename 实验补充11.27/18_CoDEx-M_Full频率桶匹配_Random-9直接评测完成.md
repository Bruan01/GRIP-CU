# CoDEx-M Full 逐题频率桶匹配 Random-9 直接生成评测完成

状态：Qwen2.5-7B-Instruct 频率桶匹配 Random-9 在冻结的 CoDEx-M 测试 cohort 上完成直接生成评测，10,311/10,311 题覆盖，阶段返回码为 0。自动队列已启动相同 cohort 的固定候选重排。

## 直接生成结果

- EM：**96.5183%（9,952/10,311）**。
- 候选有效率：99.7090%；无效候选 30 题，其中 329 题答案在给定选项内但错误，30 题答案落在选项外。
- dtype 为 bfloat16，生成长度上限 32；本轮 10,311 题均为新推理，未复用缓存结果。
- Uniform Random-9 的直接生成 EM 为 96.2370%（9,923/10,311），本组数值高 0.2813 pp。此差值是同一固定测试 cohort 上的描述性比较，尚未计算逐题区间或显著性检验；不能据此断言频率匹配带来因果收益。
- 这是直接生成 EM，不能与候选重排的 H@1/MRR/H@3 混用。Full 逐题频率匹配组的排序指标尚未完成。

## 产物与验证

逐题预测、summary、metadata、reuse 身份和完整日志保存在：

`/home/kieran/grip-cu-runs/codexm_source_controls_20261128_attempt05_seed2026/frequency_matched/evaluation/test/`

`summary.json` 记录 10,311 题；`predictions.jsonl` 行数为 10,311；`status.json` 为 `finished`，`events.jsonl` 记录评测 `returncode=0`、耗时 6,572.1 秒（约 1 小时 49 分 32 秒）。模型权重、逐题预测和日志留在仓库外。

固定候选重排已启动：`ranking/frequency_matched/status.json` 当前为 `rerank/running`，进程 PID 2933239。首题完成后状态给出的粗略吞吐约 0.37 题/秒（全量初估约 7.8 小时）；这是很早期的估值，待累计批次后再判断实际速度与 ETA。本次检查时 C/E 盘约有 22.14/12.08 GiB 可用，高于 15/3 GiB 保护线。

## 解释边界与下一步

这是单 seed、固定配置和既有测试集上的结果。当前只能报告直接生成 EM 与候选有效性；需要等固定候选重排完成，才能将 Full、Uniform Random-9、频率桶匹配 Random-9 的两条评价路径合并比较。即使 Full 接近或超过频率匹配组，也不等于证明来源机制的因果效应。
