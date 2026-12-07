# FB15K237-2 后续实验记录

状态：Phase 0 与 Phase 1 中原计划实验均已完成；Full SC-CL-9 与 M=30 的 Direct、Rerank 10,000 题评测均已完成。同口径配对比较、逐题队列校验和最终指标已归档。

## 问题与比较契约

本轮检验三件事：推理时前缀树约束是否让答案限于提示候选；只用训练关系频次构造负例能否替代冻结教师违例分；序列偏好损失及 M=30 粗排是否能保持完整 SC-CL 的效果。统一使用 FB15K237-2 10,000 题测试集、Qwen seed=2026 与 32 optimizer steps；主参照为 Full SC-CL-9 Direct EM 89.90%。指标与运行原始证据一并保存在下述路径。

## 已完成

### 推理解码与负例数敏感性

六种模型/训练组的 Direct、Trie 与 Rerank 结果及耗时见 [`fb_decoding_modes_seed2026/phase0_decoding_results.md`](../fb_decoding_modes_seed2026/phase0_decoding_results.md)。Trie 的六组 `in_list` 均为 100.00%；逐题预测、对比 CSV/JSON、队列哈希和 adapter 哈希均已归档。K=3/9/15 Direct EM 为 85.42% / 89.90% / 90.41%，见 [`fb_k_sensitivity_seed2026/RESULTS.md`](../fb_k_sensitivity_seed2026/RESULTS.md) 与论文表。

### TF-CL

训练频次匹配候选库使用 3,109 道合格题、K=9、\(\rho=1/3\)、\(\tau_f=1.0\)、seed=2026；元数据显示未打开教师分数缓存、未使用结构 profile。Direct EM=87.73%（8,773/10,000），候选内率=93.22%，平均生成耗时=0.4747 秒/题。相对 Full SC-CL-9 的 89.90% 为 −2.17 个百分点，且未达到预先设置的 88.5% 续种门槛；因此没有启动 seed=2027/2028。

完整结果、bank metadata、训练日志、训练器最终状态与逐题预测位于 `/home/kieran/grip-cu-runs/fb_phase1_followups_20261203/tf_cl_seed2026/`。训练完成后清理了该 run 的四个恢复检查点（共 10,923,664,936 bytes），保留 step-32 adapter、trainer state、配置和日志。

### M=30 粗排候选库

bank 预构造审计覆盖相同 3,109 道合格训练题。结构 Top-30 内读取冻结 GRIP 违例分 93,270 个，相对全池 724,397 个减少 87.124%；混合分布的均匀探索底覆盖整个合法池。该数字表示实际读取候选违例值数量的降幅；1.07 小时是按原全池离线成本线性外推的估计，不是本轮实测耗时。32 步训练、Direct 和 Rerank 均已完成。Direct EM=87.43%，比全池 Full SC-CL-9（89.90%）低 2.47 pp。M=30 Rerank H@1=94.98%、MRR=97.2397%、H@3=99.52%、平均 gold-vs-hardest-negative margin=0.6283、in-list=100%；每题平均打分 0.7527 秒、总解码打分 7,526.97 秒、含加载和 I/O 的总墙钟时间 7,786.34 秒，共打分 100,000 个候选续写。

为消除旧 Full 评测的 BOS 处理差异，使用当前评测器对 Full SC-CL-9 做了同队列补测：H@1=94.85%（9,485/10,000）、MRR=97.2499%、H@3=99.75%、in-list=100%；平均每题 0.7367 秒，总解码打分 7,367.43 秒，含加载和 I/O 的总墙钟时间 7,630.14 秒。两组均打分 100,000 个候选续写，候选 batch size=2。逐题核对确认 10,000 道题的 ID 顺序、题面、目标和十候选列表完全一致。M=30 相对 Full 的 H@1、MRR、H@3 差值分别为 +0.13、−0.0103、−0.23 pp；195 道题由 M=30 排对而 Full 排错，182 道题相反，配对结果整体仅多 13 道 H@1 命中。该单种子结果表明 M=30 在 rerank H@1 上与 Full 接近，但不构成多种子或显著性结论；它的 Direct EM 仍低 2.47 pp。完整逐题配对、摘要哈希及评测器说明见 [`m30_rerank_comparison.json`](m30_rerank_comparison.json)。

### SimPO listwise

- seed=2026，K=9，\(\gamma=0.5\)，复用 Full SC-CL-9 的候选 bank、Stage 1 adapter 和 32 optimizer steps。候选 bank 与 Full SC-CL-9 的 manifest 按 SHA256 完全一致（`bbb24960d747f12a6120f541afbc409a3fef4c922e9ae044e316d8fe2952c71c`），pairwise 与 listwise 两份训练契约都验证通过；审计见 `candidate_bank_identity_audit.json`。Direct EM=85.26%（8,526/10,000），候选内率=94.83%，平均生成耗时=0.4558 秒/题；比 Full SC-CL-9 的 89.90% 低 4.64 个百分点。训练器 state 确认 `global_step=32`，训练运行时间为 12,192.7 秒；Direct 解码耗时 4,558.1 秒，含模型加载和 I/O 的总评测时间为 4,810.7 秒。该实验没有运行 Rerank。
- 首个后台 supervisor 在完整 step-32 检查点后退出。campaign 重启后从该检查点恢复，未重复 optimizer step，完成 adapter 封装及 Direct 评测。依据保留的 trainer state 修正了训练元数据；恢复经过程、adapter 哈希和评测摘要保存在 `simpo_listwise_seed2026/training_recovery_audit.json`。评测核验后清理四个检查点，共释放 10,923,665,024 bytes，保留最终 adapter、step-32 trainer state 和日志。

### 训练、恢复与运行保障

- 最难单负例 pairwise SimPO，seed=2026，K=9，\(\gamma=0.5\)：32/32 步训练完成，step-4、8、12、16、20、24、28、32 检查点均核验完整；step-32 的 adapter、optimizer、scheduler、RNG、trainer state 合计 2,719,488,682 bytes，`global_step=32`、history 32 条。Direct EM=87.05%（8,705/10,000），候选内率=90.57%，均速 0.5318 秒/题、解码 5,318.2 秒、含加载和 I/O 总耗时 5,562.3 秒；相对 Full SC-CL-9 的 89.90% 低 2.85 pp，相对 TF-CL 低 0.68 pp。本组未运行 Rerank。训练 runtime 12,650 秒；逐步耗时、checkpoint 哈希、恢复尝试与日志见 `hard_pairwise_simpo_seed2026/recovery_audit.json`。评测核验后清理四个 checkpoint，释放 10,923,681,672 bytes，保留最终 adapter、step-32 trainer state 和日志。Direct 逐题文件共 10,000 行，adapter SHA256 与汇总一致。
- 先前三次训练尝试分别在 checkpoint 保存期间或首次 optimizer step 前被 WSL 重启中断，未产生可恢复状态；第四次启动被基线代码哈希保护拒绝。差异来自一个已暂存的 CLEGR 原始数据预处理文件，与本轮 FB15K237-2 训练导入路径无关；原始文件、旧契约、各次命令和日志均已保存。重建后的当前 contract 与代码快照、命令哈希一致。完整恢复时间线见 `hard_pairwise_simpo_seed2026/recovery_audit.json`。
- 用户级服务 `grip-fb-phase1-followups.service` 已启用并配置失败自动重启；WSL 登录时由 user default target 启动 campaign。
- M=30 coarse SC-CL-9，seed=2026：32/32 步训练于 2026-12-07 07:29 CST 正常完成，`global_step=32`、history 32 条、训练 runtime=11,411 秒（约 3:10:11），step-32 loss=0.264。step-1 至 step-32 分别耗时 5:47、6:12、6:05、5:45、6:03、5:56、5:51、5:56、6:21、5:54、5:39、5:37、6:15、5:38、6:04、5:59、6:03、5:43、6:10、5:54、6:22、6:18、6:14、4:13、5:55、6:15、5:54、5:53、6:17、6:11、5:55、5:51；loss 分别为 3.478、1.675、1.035、0.816、0.772、0.599、0.496、0.489、0.655、0.421、0.396、0.403、0.347、0.334、0.320、0.304、0.299、0.307、0.303、0.290、0.294、0.278、0.287、0.279、0.271、0.264、0.257、0.261、0.263、0.271、0.251、0.264，平均约 5:56/步。step-4、8、12、16、20、24、28、32 检查点均已核验可恢复，包含 adapter、optimizer、scheduler、RNG 和 trainer state；`global_step` 与 history 均匹配，SHA256 和文件大小见运行目录 `recovery_audit.json`。Direct EM=87.43%（8,743/10,000），in-list=91.59%，均速 0.5012 秒/题、解码耗时 5,011.9 秒、含加载和 I/O 总耗时 5,250.0 秒；比全池 Full SC-CL-9（89.90%）低 2.47 pp。预测文件共 10,000 行，评测 adapter SHA256 与 step-32 检查点一致。Rerank 全量完成 10,000/10,000 题：H@1=94.98%（9,498/10,000）、MRR=97.2397%、H@3=99.52%、mean gold-vs-best-negative margin=0.6283、in-list=100%；均速 0.7527 秒/题，解码打分 7,526.97 秒，含加载和 I/O 的总墙钟 7,786.34 秒，累计打分 100,000 个候选续写。逐题预测、identity、heartbeat、summary、adapter 哈希和自动清理记录保存在 `/home/kieran/grip-cu-runs/fb_phase1_followups_20261203/coarse_m30_seed2026/`。同口径 Full 补测也已完成：10,000 题 H@1=94.85%、MRR=97.2499%、H@3=99.75%、in-list=100%；均速 0.7367 秒/题，总解码打分 7,367.43 秒、含加载和 I/O 墙钟 7,630.14 秒。与 M=30 的逐题比较确认队列和题目候选完全一致；Full 预测、identity、heartbeat 和 summary 位于 `/home/kieran/grip-cu-runs/fb_phase1_followups_20261203/full_current_rerank_seed2026/`。

In-Prompt-9 未运行：审计发现 12,136 个训练 QA 提示均未内嵌干扰候选。\(\tau_f=0.5\) 可选敏感性参数也未运行。0.5B smoke 仅证明训练入口可走通；其 4 条输出格式错误，EM=0/4，不作为方法效果证据。

## 环境、恢复与产物

- 主训练使用 `/home/kieran/miniconda3/envs/guardenv/bin/python`、RTX 3090、bfloat16；该环境在当前记录时报告 Python 3.10.19、Torch 2.13.0+cu130、Transformers 5.20.1。Full SC-CL 参照的 `environment_latest.json` 也记录 Torch 2.13.0、Transformers 5.20.1；虽然仓库说明提及 Torch 2.12.0+cu130，实测版本与参照环境一致。
- 长期训练输出、日志、快照和恢复点均写入 `/home/kieran/grip-cu-runs/fb_phase1_followups_20261203/`；基础模型缓存位于 E 盘并只读。TF-CL 一次中断后从完整 step-16 检查点恢复；不完整的 step-24 恢复目录经审计后删除，最终 step-24/32 均已验证完整。
- 后台 campaign 状态文件：`/home/kieran/grip-cu-runs/fb_phase1_followups_20261203/remaining_campaign_status.json`；总控日志：`/home/kieran/grip-cu-runs/fb_phase1_followups_20261203/campaign_supervisor.log`。

## 结论与下一步

当前证据不支持以 TF-CL 或 SimPO 替代冻结教师版：TF-CL 单种子比 Full Direct EM 低 2.17 pp，SimPO listwise 低 4.64 pp，hard-pairwise SimPO 低 2.85 pp。M=30 的 Direct EM 低 2.47 pp；同一评测器下的 rerank H@1 为 94.98% 对 94.85%，逐题配对仅净增 13 个 H@1 命中，MRR 与 H@3 差值均很小。该结果支持继续报告其 rerank 质量接近 Full，同时清楚保留 Direct EM 差距及单种子限制。M=30 的违例值读取量减少 87.124% 是实测计数；将离线成本折算为 1.07 小时仍只是线性估计。
