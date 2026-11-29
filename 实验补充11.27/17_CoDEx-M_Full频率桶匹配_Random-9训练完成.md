# CoDEx-M Full 逐题频率桶匹配 Random-9 训练完成

状态：Qwen2.5-7B-Instruct 的 Full 逐题频率桶匹配 Random-9 已按预设完成 32/32 个优化步，adapter 与 step-32 checkpoint 均已保存。自动队列已进入直接生成测试评估，尚无该组测试结果。

## 冻结配置与训练结果

- 数据集与基座：CoDEx-M，Qwen2.5-7B-Instruct；seed 2026，K=9。
- 对照定义：每道训练 QA 的 Random-9 候选数按 Full 对应候选库诱导的 `floor(log2(train edge count))` 频率桶配额匹配；候选库预检覆盖 2,715/2,715 条候选损失 QA，未发生频率回退，训练实体对均核验通过。全训练集含 12,300 条 QA。
- 测试 cohort：冻结的 10,311 题，每题 10 个选项。沿用本轮已冻结配置，训练停止点为 32 个更新；该数值是合同停止点，不是 scheduler 的全部 125 步。
- 训练日志记录 32/32 步、`train_runtime≈10,270` 秒（约 2 小时 51 分）。最后一步日志：total loss 0.2925、generation loss 0.2897、candidate loss 0.002808。训练损失只记录运行，不作为测试性能或机制证据。
- `checkpoint-16` 和 `checkpoint-32` 均存在；step-32 trainer state 为 `global_step=32`。step-32 checkpoint 约 2.2 GiB。因 tokenizer/embedding 尺寸调整，PEFT 保存嵌入层的提示为预期行为；adapter 保存正常。

## 产物与评估状态

模型、权重、候选库、训练日志和 checkpoint 保存在仓库外运行目录：

`/home/kieran/grip-cu-runs/codexm_source_controls_20261128_attempt05_seed2026/frequency_matched/`

训练日志为 `logs/train_01.log`。训练结束后自动启动直接生成评估，当前状态 `eval_test/running`，PID 2843340；逐题输出写入 `evaluation/test/`，完整进度见 `logs/eval_test_01.log`。本次检查时模型已加载并开始生成（1/10,311），GPU 显存约 16.6/24.6 GiB，利用率约 41%。

本次检查可用空间：C 盘约 22.17 GiB、E 盘约 12.08 GiB，仍高于自动保护线（C 盘 15 GiB、E 盘 3 GiB）。未将权重或原始日志复制进仓库。

## 解释边界与下一步

当前仅确认训练阶段成功，尚不能比较 Full、Uniform Random-9 与频率匹配 Random-9。直接生成测试评估完成后，自动队列还会执行同一 10 选项候选池上的固定候选重排；完成这两条评价路径并汇总后再作描述性判断。证据仍是单 seed、固定训练配置和既有测试集，不能据此声称因果机制。
