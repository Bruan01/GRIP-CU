# CoDEx-M Uniform Random-9 固定候选重排完成

状态：Qwen2.5-7B-Instruct 的 Uniform Random-9 已在冻结的 CoDEx-M 测试 cohort 上完成固定 10 选项重排，覆盖 10,311/10,311 题。自动队列已转入 Full 逐题频率桶匹配 Random-9 的训练。

## 结果

| 组别 | H@1 | MRR | H@3 | H@10 |
|---|---:|---:|---:|---:|
| Full 参考模型 | 96.7219% | 98.2203% | 99.7381% | 100.0000% |
| Uniform Random-9 | 96.5474% | 98.1281% | 99.6897% | 100.0000% |
| Full − Uniform Random-9 | +0.1746 pp | +0.0922 pp | +0.0485 pp | 0.0000 pp |

Uniform Random-9 的直接生成 EM 另为 96.2370%（9,923/10,311），见第15条。直接生成 EM 与固定候选重排指标来自不同评价路径，不应混作同一指标。本阶段尚未计算 Full 与 Random-9 的逐题配对置信区间或显著性检验；差值仅作描述性比较。

## 产物与核验

逐题重排预测、摘要、运行状态、心跳和日志保存在：

`/home/kieran/grip-cu-runs/codexm_source_controls_20261128_attempt05_seed2026/ranking/random9/`

重排摘要记录 10,311 题全部完成，`predictions.jsonl` 行数为 10,311，阶段状态为 `finished`。指标与 Full 参考组采用同一 CoDEx-M 测试 cohort、10 选项候选池及重排评价脚本。模型权重、日志和逐题文件均保留在仓库外的运行目录。

## 解释边界

这是单 seed、固定配置和既有测试集上的描述性结果。Full 在 H@1、MRR、H@3 上略高，H@10 相同；这些差值本身不建立统计显著性，也不证明候选来源机制的因果贡献。逐题频率桶匹配组尚未训练和评测，当前不能由本阶段结果得出来源对照结论。

## 下一阶段

Full 诱导的逐题 `floor(log2(train edge count))` 频率桶匹配 Random-9 已开始训练：Qwen2.5-7B-Instruct、seed 2026、固定 32 个更新。最新状态及日志位于同一运行根目录的 `frequency_matched/status.json` 和 `frequency_matched/logs/train_01.log`。
