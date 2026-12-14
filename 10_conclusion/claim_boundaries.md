# Claim Boundaries and Possible Conclusions

> **历史记录** · 2026 年 8 月的 RecurrentGRIP 结论边界，仅适用于当时的实验。 [最新正式报告](../08_experiments/Hard_Negative_Contrastive_GRIP/results/archive/ccfb_stage1_seed2026/REPORT.md) · [当前修订计划](../08_experiments/Hard_Negative_Contrastive_GRIP/PAPER_STORY_AND_REVISION_PLAN.md)

更新日期：2026-08-28

## 当前阶段允许的表述

- RecurrentGRIP 是一个待验证的 executable parametric graph memory 假设；
- 其核心是共享执行机制与图专属参数记忆的分离；
- CLEGR pilot 将决定是否进入完整实现。

## 实验后可能形成的强结论

### 若 H1–H4 均成立

可以结论：

> 图专属参数记忆可以被共享递归模块作为近似图转移程序执行，且递归状态与真实图搜索深度具有表征和因果对应关系。

### 若只提升准确率，但机制证据失败

只能结论：

> 共享递归计算改善了闭卷多跳图问答，但当前证据不足以证明其实现了逐跳图算法。

### 若只在 CLEGR 有效

只能结论：

> RecurrentGRIP 在可控合成图上表现出长度外推，但真实知识图谱中的外部有效性尚未建立。

### 若真实 KG 有效但长度外推失败

可以转为：

> Recurrence 是参数图知识的增强调用机制，但不是系统性的算法长度外推方法。

### 若 Pilot 失败

需要保留负结果：

> 仅将共享 recurrent block 接入 GRIP 不足以把静态参数记忆转化为可执行图程序，瓶颈可能位于图写入表示或执行器—记忆接口。

## 不计划声称

- 参数记忆全面替代 KG-RAG；
- 在所有图任务上实现通用算法推理；
- LoRA 精确等价于邻接矩阵；
- recurrence 次数严格等于人类可解释推理步数；
- 单篇论文同时解决动态图更新、纠错和图内化。
