# llama_fb15k237_2_b1_rank

状态：已完成并通过本阶段验证。
记录时间：2026-11-27T20:44:41+08:00

- 数据集：fb15k237_2
- 任务：rank
- 实际耗时：2.173小时

## 实际结果

- n：10000
- h1_percent：84.55000000
- mrr_percent：90.93730556
- h3_percent：97.11000000

## 验证和边界

本记录只对应上列已完成阶段；训练完成不等于测试完成，直接EM与重排分开，未测指标不填值。
所有结果为seed2026固定本地协议；不声称等FLOPs、跨种子稳定性或结构独立因果收益。
评测阶段已核对完整样本数；重排另核对逐题候选分数、排名和原选项；训练核对实际32优化步。

## 产物

- 本阶段结果：`/mnt/c/users/administrator/desktop/实验/grip-cu/11_paper/artifacts/review_followup_20261126/completed_slices/llama_fb15k237_2_b1_rank.json`
- 运行记录：`/home/kieran/grip-cu-runs/sccl_review_followup_20261126/stages/llama_fb15k237_2_b1_rank.json`
- 模型/评测工作目录：`/home/kieran/grip-cu-runs/sccl_review_followup_20261126/llama_fb15k237_2_b1`
- 日志：`/home/kieran/grip-cu-runs/sccl_review_followup_20261126/logs/llama_fb15k237_2_b1_rank.log`
- 结果文件SHA256：`03ce92606c626a18a497467d6e502efcf6284ddba2a66e15a970df394ae77787`

模型权重保留原位置，不复制进本文件夹。
