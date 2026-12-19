# qwen_fb_profile_rank

状态：已完成并通过本阶段验证。
记录时间：2026-11-27T13:03:04+08:00

- 数据集：fb15k237_2
- 任务：rank
- 实际耗时：2.198小时

## 实际结果

- n：10000
- h1_percent：94.55000000
- mrr_percent：97.05904762
- h3_percent：99.60000000

## 验证和边界

本记录只对应上列已完成阶段；训练完成不等于测试完成，直接EM与重排分开，未测指标不填值。
所有结果为seed2026固定本地协议；不声称等FLOPs、跨种子稳定性或结构独立因果收益。
评测阶段已核对完整样本数；重排另核对逐题候选分数、排名和原选项；训练核对实际32优化步。

## 产物

- 本阶段结果：`/mnt/c/users/administrator/desktop/实验/grip-cu/11_paper/artifacts/review_followup_20261126/completed_slices/qwen_fb_profile_rank.json`
- 运行记录：`/home/kieran/grip-cu-runs/sccl_review_followup_20261126/stages/qwen_fb_profile_rank.json`
- 模型/评测工作目录：`/home/kieran/grip-cu-runs/sccl_review_followup_20261126/qwen_fb_profile`
- 日志：`/home/kieran/grip-cu-runs/sccl_review_followup_20261126/logs/qwen_fb_profile_rank.log`
- 结果文件SHA256：`e82f3d38789ea7d9b81954d17d3b85efc383bcecaba3bf971b076b9f6d235ff0`

模型权重保留原位置，不复制进本文件夹。
