# qwen_fb_generation_only_test

状态：已完成并通过本阶段验证。
记录时间：2026-11-27T06:02:46+08:00

- 数据集：fb15k237_2
- 任务：test
- 实际耗时：2.102小时

## 实际结果

- n：10000
- direct_em_percent：86.17000000

## 验证和边界

本记录只对应上列已完成阶段；训练完成不等于测试完成，直接EM与重排分开，未测指标不填值。
所有结果为seed2026固定本地协议；不声称等FLOPs、跨种子稳定性或结构独立因果收益。
评测阶段已核对完整样本数；重排另核对逐题候选分数、排名和原选项；训练核对实际32优化步。

## 产物

- 本阶段结果：`/mnt/c/users/administrator/desktop/实验/grip-cu/11_paper/artifacts/review_followup_20261126/completed_slices/qwen_fb_generation_only_test.json`
- 运行记录：`/home/kieran/grip-cu-runs/sccl_review_followup_20261126/stages/qwen_fb_generation_only_test.json`
- 模型/评测工作目录：`/home/kieran/grip-cu-runs/sccl_review_followup_20261126/qwen_fb_generation_only`
- 日志：`/home/kieran/grip-cu-runs/sccl_review_followup_20261126/logs/qwen_fb_generation_only_test.log`
- 结果文件SHA256：`92a2cf39fc9f37f0afe7d4f8f3c96ca161424b3cd870fbec9cbf2a9c677b0fac`

模型权重保留原位置，不复制进本文件夹。
