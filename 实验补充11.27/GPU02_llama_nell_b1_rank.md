# llama_nell_b1_rank

状态：已完成并通过本阶段验证。
记录时间：2026-11-27T02:47:14+08:00

- 数据集：nell23k
- 任务：rank
- 实际耗时：1.164小时

## 实际结果

- n：4943
- h1_percent：82.13635444
- mrr_percent：89.31993777
- h3_percent：96.23710297

## 验证和边界

本记录只对应上列已完成阶段；训练完成不等于测试完成，直接EM与重排分开，未测指标不填值。
所有结果为seed2026固定本地协议；不声称等FLOPs、跨种子稳定性或结构独立因果收益。
评测阶段已核对完整样本数；重排另核对逐题候选分数、排名和原选项；训练核对实际32优化步。

## 产物

- 本阶段结果：`/mnt/c/users/administrator/desktop/实验/grip-cu/11_paper/artifacts/review_followup_20261126/completed_slices/llama_nell_b1_rank.json`
- 运行记录：`/home/kieran/grip-cu-runs/sccl_review_followup_20261126/stages/llama_nell_b1_rank.json`
- 模型/评测工作目录：`/home/kieran/grip-cu-runs/sccl_review_followup_20261126/llama_nell_b1`
- 日志：`/home/kieran/grip-cu-runs/sccl_review_followup_20261126/logs/llama_nell_b1_rank.log`
- 结果文件SHA256：`0a87b83b7624f24ef16c619a9d91140063464db6eca7ac79babde60fc1ab659c`

模型权重保留原位置，不复制进本文件夹。
