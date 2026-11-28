# CoDEx-M Uniform Random-9 直接生成评测完成

状态：Qwen2.5-7B-Instruct Uniform Random-9 在冻结的 CoDEx-M 测试 cohort 上完成 10,311/10,311 题直接生成；自动队列已启动相同 cohort 的固定 10 选项候选重排。

## 直接生成结果

- EM：96.2370%（9,923/10,311）。
- 候选有效率：99.4472%；无效候选 57 题，其中 331 题回答落在给定选项内但错误，57 题回答落在选项外。
- 10,311 题均为本次新生成，无共享缓存复用；生成长度上限 32，dtype 为 bfloat16。
- 这是直接生成指标，不能与候选重排 H@1/MRR 混为一谈；Full 与频率匹配组的直接生成和排序结果还未齐全，当前不据此判断候选来源优劣。

## 产物与运行状态

逐题预测、summary、metadata、reuse 身份和完整日志保存在：

`/home/kieran/grip-cu-runs/codexm_source_controls_20261128_attempt05_seed2026/random9/evaluation/test/`

直接评测阶段返回码为 0，运行时间 6,329.5 秒；完整评测日志位于 `random9/logs/eval_test_01.log`。随后已启动 Random-9 固定候选重排，当前状态为 `rerank` 运行中（PID 2617851）；下一个控制臂仍是 Full 逐题频率桶配额匹配 Random-9。

本结果为单 seed、既有测试集、固定获选配置下的观察值；训练配置未依测试分数调整。候选池仍为每题 10 个选项，不是全关系 filtered ranking。
