# CoDEx-M Uniform Random-9 训练完成

状态：Uniform Random-9 控制组已按预设完成 32/32 个优化步；直接生成测试评测已自动启动并仍在运行。本记录只确认训练阶段完成，不报告测试性能，也不把训练损失解释为方法收益。

## 冻结配置与训练结果

- 数据集与基座：CoDEx-M，Qwen2.5-7B-Instruct；seed 2026，K=9。
- 控制组：固定训练集 Uniform Random-9 候选库，使用既定候选损失训练配置；与 Full 参考模型沿用同一获选配置。训练 QA 12,300 条，候选损失 QA 2,715 条；原始测试 cohort 为 10,311 题、每题 10 个选项。
- 训练停止：定制停止点 `stop_after_step=32` 已到达；`trainer_state.json` 中 `global_step=32`，虽 scheduler `max_steps=125`，本次按已冻结训练合同停止于 32 步。
- 训练器记录的 `train_runtime` 为 9,898 秒。该数值只作为运行成本元数据；训练损失不作测试性能或机制证据。
- `checkpoint-16` 与 `checkpoint-32` 均存在，且 step-32 的 trainer state 核验为 `global_step=32`。每个 checkpoint 约 2.2 GiB，较大文件来自 resized embedding 的保存；两个检查点均留在外部运行目录，不复制进仓库。

## 产物与后续队列

完整权重、训练日志、配置和恢复检查点保存在：

`/home/kieran/grip-cu-runs/codexm_source_controls_20261128_attempt05_seed2026/random9/`

训练结束后自动进入 `eval_test`，当前进程 PID 为 2530095；输出将写入 `random9/evaluation/test/`。后续仍需完成直接 EM 评估、固定 10 选项候选重排，再训练和评估 Full 逐题频率桶匹配 Random-9。所有结果仍是单 seed、固定获选配置与既有测试集的条件性证据；在结果汇总完成前不作来源优劣结论。

保存后磁盘约剩 C 盘 28.5 GiB、E 盘 12.1 GiB，均高于自动保护线（C 盘 15 GiB、E 盘 3 GiB）。运行日志显示训练正常结束并自动切换评测；评测日志已加载本地 Qwen 权重，尚未产出完整题目预测。
