# 补充实验与复用来源

**[正式主表](../REPORT.md)** 使用 FB15k-237 的 10,000 道主测题。10,458 道独立确认题单列，两个题集不能合并计算。

| 来源 | 用途 |
| --- | --- |
| [Llama / FB15k-237 闭集打分](llama_fb15k237_candidate_results.json) | 复核原有主测打分，主指标按统一规则重算 |
| [Llama / FB15k-237 生成审计](llama_fb15k237_generation_audit.json) | 自由生成错误分析 |
| [Llama / FB15k-237 独立确认集](llama_fb15k237_confirmation_results.json) | 10,458 题的补充验证 |
| [Llama / WN18RR 强基线](llama_wn18rr_strong_b1_results.json) | 另一个训练规则下的 B1 对照 |
| [Qwen / FB15k-237 教师置换](qwen_fb15k237_teacher_shuffle_results.json) | 早期生成对照。含闭集结果的完整比较见[正式配对表](../paired.csv) |

[来源与校验值](../../../../scripts/ccfb_stage1/sources.json) · [统一统计口径](../../../../scripts/ccfb_stage1/README.md)
