# 结论与适用范围

**[正式报告 · 2026-12-14](../08_experiments/Hard_Negative_Contrastive_GRIP/results/archive/ccfb_stage1_seed2026/REPORT.md)**　|　[论文修订计划](../08_experiments/Hard_Negative_Contrastive_GRIP/PAPER_STORY_AND_REVISION_PLAN.md)

- 主分析比较同一骨干和题集上的本地 B1 与 Soft-Mix。原论文报告值用于外部参照。
- 题目级 Micro 和关系级 Macro 需分别解读。两种骨干在 FB15k-237 上都出现 Greedy Macro 下降、闭集 Macro 上升的情况。
- 配对检验适用于单次训练下的题目差异。额外种子和独立确认集按各自协议另列。

[旧结论边界](claim_boundaries.md)记录早期 RecurrentGRIP 试验。

<details>
<summary>结论写作模板</summary>

## 目标
总结真正得到的科研结论。

## 应包含
1. 我们研究了什么问题
2. 为什么现有方法不足
3. 我们提出了什么
4. 实验说明了什么
5. 最重要的科学 / 工程结论是什么
6. 有什么 limitation
7. 下一步可以做什么

## 注意
Conclusion 不是重复 Introduction。
重点是“经过实验后，我们现在知道了什么”。

</details>
