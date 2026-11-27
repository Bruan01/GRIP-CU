# qwen_fb_generation_only_train

状态：已完成并通过本阶段验证。
记录时间：2026-11-27T03:45:39+08:00

- 数据集：fb15k237_2
- 任务：train
- 实际耗时：0.884小时

## 实际结果

- optimizer_steps：32

## 验证和边界

本记录只对应上列已完成阶段；训练完成不等于测试完成，直接EM与重排分开，未测指标不填值。
所有结果为seed2026固定本地协议；不声称等FLOPs、跨种子稳定性或结构独立因果收益。
评测阶段已核对完整样本数；重排另核对逐题候选分数、排名和原选项；训练核对实际32优化步。

## 产物

- 本阶段结果：`/mnt/c/users/administrator/desktop/实验/grip-cu/11_paper/artifacts/review_followup_20261126/completed_slices/qwen_fb_generation_only_train.json`
- 运行记录：`/home/kieran/grip-cu-runs/sccl_review_followup_20261126/stages/qwen_fb_generation_only_train.json`
- 模型/评测工作目录：`/mnt/e/GRIP-CU/artifacts/sccl_review_followup_20261126/fb_generation_only`
- 日志：`/home/kieran/grip-cu-runs/sccl_review_followup_20261126/logs/qwen_fb_generation_only_train.log`
- 结果文件SHA256：`7784e7c0365d908aa847a4276584aec19902f08459e479b0944505c1fda91c51`

模型权重保留原位置，不复制进本文件夹。
