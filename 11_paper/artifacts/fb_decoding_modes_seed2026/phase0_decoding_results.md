# FB15K237-2 Phase 0：推理期约束解码结果

## 协议与校验

- 六个模型适配器均在同一 10,000 题测试队列上评估；Direct 与 Trie 的题目、问题文本和目标哈希一致：`0615a7938ca7136a91983c95fa16ac7f5fa1d4b30533eba0606fdf021515125d`。
- Direct 与 Trie 均使用 batch size 2、贪心解码、最多 32 个新 token。耗时列是生成阶段秒/题；壁钟耗时含模型加载和 I/O，见相邻 JSON/CSV。
- Trie 只开放提示中列出的十个候选关系对应的 `<answer>…</answer>` token 序列及 EOS。六组全量结果的 `in_list` 均为 100.00%；20 题格式试跑及 tokenizer 目标串严格往返校验通过。
- Rerank 使用已归档的十候选序列打分结果；秒/题为原始归档计时，来源与 adapter hash 校验状态记在 `decoding_mode_comparison.csv`。
- 执行环境为 `/home/kieran/miniconda3/envs/guardenv/bin/python`，RTX 3090 24 GB；全量 Direct 与 Trie 均完成，无 OOM。

## 结果

| 模型 / 训练组 | Direct EM | Trie EM | Trie `in_list` | Rerank H@1 | Direct 秒/题 | Trie 秒/题 | Rerank 秒/题 |
|---|---:|---:|---:|---:|---:|---:|---:|
| Qwen λ=0 | 86.09% | 91.00% | 100.00% | 93.93% | 0.452 | 0.513 | 0.790 |
| Qwen Random-9 | 86.50% | 90.01% | 100.00% | 93.68% | 0.455 | 0.456 | 0.737 |
| Qwen Full SC-CL-9 | 89.88% | 92.43% | 100.00% | 94.85% | 0.470 | 0.489 | 0.757 |
| Qwen Violation-only-9 | 87.08% | 91.64% | 100.00% | 95.51% | 0.458 | 0.480 | 0.780 |
| Llama λ=0 | 64.21% | 70.14% | 100.00% | 84.55% | 0.651 | 0.544 | 0.779 |
| Llama Full SC-CL-9 | 74.65% | 75.67% | 100.00% | 95.22% | 0.596 | 0.541 | 0.798 |

## 解读边界

- Trie 相对 Direct 的 EM 增益分别为 Qwen λ=0 +4.91、Random-9 +3.51、Full +2.55、Violation-only +4.56 个百分点，Llama λ=0 +5.93、Full +1.02 个百分点。Trie 的 100% 候选内率是解码约束的定义性结果；应与自由生成 EM 分开解读。
- 本轮实测 Direct 与 Trie 使用相同 batch size；Rerank 计时来自归档评测，表中同时报告其候选打分精度与原始速度，避免把不同执行模式的秒数当成完全同口径延迟。
- 归档 Direct EM 与本轮重测仅有小幅差异：Qwen λ=0 −0.08pp、Random-9 +0.02pp、Full −0.02pp、Violation-only −0.01pp、Llama λ=0 −0.01pp、Llama Full +0.23pp。归档值保留在原始记录中，本报告采用本轮 10,000 题重测值。

## 负例数敏感性补测

K=3/9/15 的无约束 Direct EM 已补齐至论文表：85.42% / 89.90% / 90.41%。与之对应的 rerank H@1 为 95.28% / 94.85% / 95.03%。题目队列一致，详见 `../fb_k_sensitivity_seed2026/direct_em_completion_audit_20261204.json` 与 `../fb_k_sensitivity_seed2026/result.json`。

## 可复现产物

- 本表完整数值、逐模型路径、adapter 哈希和计时口径：`decoding_mode_comparison.csv`、`decoding_mode_comparison.json`。
- 六组逐题预测、配置身份、心跳及汇总文件保存在 `/home/kieran/grip-cu-runs/fb_phase1_followups_20261203/{direct_full,trie_full}/`。
- K=3/15 Direct 的逐题预测与汇总保存在 `/home/kieran/grip-cu-runs/fb_phase1_followups_20261203/k_sensitivity_direct/`；K=9 Full 复用已归档的 10,000 题预测。
