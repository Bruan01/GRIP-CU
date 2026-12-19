# FB15K237-2 推理核查结果

全表基于同一 10,000 题测试集。Trie/Rerank 的 in-list 应为 100%；Direct EM 来自已保存的 direct-evaluation summaries。M=30 Rerank 复用同检查点、同评测器的既有完整输出。

## Phase 1 候选损失与 M=30

| 方法 | Direct EM | Trie EM | Trie in-list | Rerank H@1 | Rerank MRR | Rerank H@3 | Gold margin |
|---|---:|---:|---:|---:|---:|---:|---:|
| Full | 89.88 | 92.43 | 100.00 | 94.85 | 97.25 | 99.75 | 0.667016 |
| TF-CL | 87.73 | 90.55 | 100.00 | 93.75 | 96.61 | 99.59 | 0.505135 |
| SimPO listwise | 85.26 | 86.69 | 100.00 | 90.70 | 94.85 | 99.01 | 0.377519 |
| Hard-pairwise SimPO | 87.05 | 91.69 | 100.00 | 95.34 | 97.42 | 99.59 | 0.567852 |
| M=30 | 87.43 | 91.47 | 100.00 | 94.98 | 97.24 | 99.52 | 0.628315 |

## 三臂九 adapter

| Seed | Arm | Direct EM | Trie EM | Trie in-list | Rerank H@1 | MRR | H@3 | Gold margin |
|---:|---|---:|---:|---:|---:|---:|---:|---:|
| 2026 | full | 89.90 | 92.43 | 100.00 | 94.85 | 97.25 | 99.75 | 0.667016 |
| 2026 | random9 | 86.48 | 90.01 | 100.00 | 93.68 | 96.57 | 99.56 | 0.555315 |
| 2026 | generation_only | 86.17 | 91.00 | 100.00 | 93.93 | 96.66 | 99.42 | 0.415173 |
| 2027 | full | 86.30 | 87.78 | 100.00 | 92.32 | 95.72 | 99.23 | 0.453797 |
| 2027 | random9 | 87.30 | 90.21 | 100.00 | 93.59 | 96.52 | 99.57 | 0.583653 |
| 2027 | generation_only | 83.22 | 88.46 | 100.00 | 92.56 | 95.87 | 99.27 | 0.328040 |
| 2028 | full | 88.84 | 90.83 | 100.00 | 94.05 | 96.76 | 99.47 | 0.603992 |
| 2028 | random9 | 81.10 | 89.17 | 100.00 | 95.33 | 97.46 | 99.62 | 0.646573 |
| 2028 | generation_only | 88.89 | 92.22 | 100.00 | 94.91 | 97.19 | 99.54 | 0.423484 |

### Seed-level mean ± sample SD

| Arm | Direct EM | Trie EM | Rerank H@1 | Rerank MRR |
|---|---:|---:|---:|---:|
| full | 88.35 ± 1.85 | 90.35 ± 2.36 | 93.74 ± 1.29 | 96.58 ± 0.78 |
| random9 | 84.96 ± 3.37 | 89.80 ± 0.55 | 94.20 ± 0.98 | 96.85 ± 0.53 |
| generation_only | 86.09 ± 2.84 | 90.56 ± 1.92 | 93.80 ± 1.18 | 96.58 ± 0.67 |

### 配对训练种子检验

| 指标 | 对照 | Full−对照逐种子差值（pp） | 平均差（pp） | 配对 t 检验 p | 精确符号检验 p |
|---|---|---|---:|---:|---:|
| trie_em_percent | random9 | +2.42, -2.43, +1.66 | +0.55 | 0.7500 | 1.0000 |
| rerank_h1_percent | random9 | +1.17, -1.27, -1.28 | -0.46 | 0.6293 | 1.0000 |
| rerank_mrr_percent | random9 | +0.68, -0.80, -0.70 | -0.27 | 0.6237 | 1.0000 |
| trie_em_percent | generation_only | +1.43, -0.68, -1.39 | -0.21 | 0.8246 | 1.0000 |
| rerank_h1_percent | generation_only | +0.92, -0.24, -0.86 | -0.06 | 0.9189 | 1.0000 |
| rerank_mrr_percent | generation_only | +0.59, -0.15, -0.44 | -0.00 | 0.9995 | 1.0000 |

Run-level comparisons use paired tests across the three training seeds. Query-level McNemar results, if consulted, are secondary fixed-checkpoint comparisons and do not estimate seed variance. With n=3, t-tests have 2 degrees of freedom and low power.

## Low-cost audits

Llama boundary sample and M=30 uniform-pool scope are recorded in `llama_full_trie_rerank_error_sample.json` and `m30_sampler_scope_audit.json`.
