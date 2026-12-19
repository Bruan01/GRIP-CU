# FB15K237-2 推理核查与补测计划

## 父结果与要回答的问题

父结果为 `fb_decoding_modes_seed2026`、`fb_followup_campaign_seed2026` 和已完成的三臂 seed 扩展训练。目标是在进入下一训练阶段前回答三个问题：

1. Llama Full 中 Rerank 正确、Trie 错误的差距是否来自 tokenizer/prompt 边界实现错误，还是解码目标不同。
2. M=30 的均匀底项是否覆盖每题完整合法关系池；补齐 Phase 1 候选损失模型的 Trie 与 Rerank 指标。
3. 已有 2026/2027/2028 三种子、三训练臂共九个 adapter 在 Trie EM 与 Rerank H@1 上是否比自由 Direct 稳定。

## 已完成的低成本切片

- Llama Full 的 Trie/Rerank 两份 10,000 题逐题输出具有相同 question ID 顺序、题面、gold 和候选列表。共发现 2,018 题 Rerank 排对、Trie 排错。
- 从该错误列表按测试题顺序取 20 个均匀分位样本。用同一 Llama-3.1 tokenizer 对实际 `GRIPEvalDataset` prompt 及十个候选续写做边界编码检查；200/200 条均精确往返、prompt 前缀稳定且 continuation IDs 与 Trie 编码一致，mismatch=0。20 条中 gold 与 Trie 答案都共享 `<answer>` 的前两 token，首个关系 token 分支在 token index 2 分叉。逐题、逐候选记录见 `llama_full_trie_rerank_error_sample.json`。
- M=30 bank 逐题核查 3,109 行：每题读取 30 个 Top-M GRIP 违例值；均匀底项覆盖完整的题内合法池。题内合法池受过滤和 gold 排除影响，大小为 227–232，而非每题固定 233。审计结果见 `m30_sampler_scope_audit.json`。

## 需要运行的推理切片

- 三个现有候选损失模型：TF-CL、SimPO listwise、hard-pairwise SimPO，各跑 Trie 与 Rerank。
- M=30：跑 Trie；复用前一阶段同一当前评测器的 10,000 题 Rerank 结果及 margin。
- 九个既有 Qwen adapter：Full、Random-9、generation-only × seeds 2026/2027/2028，各有 Trie 与 Rerank 指标。Full/Random-9 的 2026 Trie、Full 的 2026 Rerank，以及 Random-9 的 2026 Rerank 复用经身份/评分规则核验的完整 10,000 题产物；Random-9 Rerank 还核对了 adapter SHA256、cohort、代码摘要、score rule 和逐题候选/目标，复用依据记录在 `reused_prior_evaluations.json`。其余结果由本次队列运行。
- 队列矩阵为 25 个全量结果，其中 4 个经审计复用、21 个需新跑。Phase 1 候选损失模型各跑 Trie 与 Rerank，M=30 跑 Trie 并复用同一当前评测器已有的 Rerank。
- 汇总脚本 `08_experiments/Hard_Negative_Contrastive_GRIP/scripts/summarize_fb_inference_audit.py` 将在队列完成后逐题校验原测试集的 ID、question、gold 和十候选，再生成 Phase 1 表、九 adapter 表及跨种子统计。训练 seed 是主统计单位；固定检查点 query-level McNemar 按 seed 单独列出，不跨种子合并。
- 汇总脚本 CLI/import 预检通过（guardenv Python 3.10.19，SciPy 1.15.3）；尚未运行完整汇总，因为必需队列结果尚未全部完成。
- 运行器完成结果识别复核：`build_jobs()` + `is_complete()` 当前识别出且仅识别出四份完整可复用输出（2026 Full/Random-9 Trie/Rerank），其余结果尚未完成。
- 对首个在跑的 TF-CL Trie 切片逐题回查原始测试集：截至 20:34 的 5,668 行，question ID、归一化后的 question 文本、gold 和十候选顺序全部一致。源样本的 question 是单元素 list，汇总脚本已按实际评测器行为取首项归一化；初次未归一化的比较只发现这一表现形式差异，修正后无内容错配。
- 统一 FB15K237-2 同一 10,000 题测试文件、max_new_tokens=32、greedy decoding、generation batch=2、candidate batch=2；无训练。

## 资源与恢复

- 单卡 RTX 3090 24 GB；当前 Trie 峰值分配约 14.56 GiB，未见 OOM；`/home` 盘余量约 718 GB，E 盘模型缓存只读且余量约 13 GB。
- 空间复查：当前 campaign 根目录约 59 MB，输出写在 `/home`；E 盘 `/mnt/e/GRIP-CU` 约 79 GB，其中模型缓存约 31 GB、归档 artifacts 约 73 GB，未发现 `.tmp`、`.partial` 或 core dump 可安全清理。未删除已留存检查点或研究归档；本次运行不向只读模型缓存写文件。
- 新 job 依旧单卡串行执行，不并行抢占显存。此前同配置完整 Rerank 约 2.12 h/题集；截至首个 Trie 的 5,900/10,000 心跳，按其实际墙钟吞吐估计该 job 约 1.99 h。按 11 个新 Trie 与 10 个新 Rerank 汇总，预计总计约 43 GPU 小时，20:36 后约余 42 小时；首个 job 完成后再校准。
- 输出写入 `/home/kieran/grip-cu-runs/fb_inference_audit_20261207/`。评测器逐题 fsync，campaign supervisor 逐 job 更新状态；用户级 systemd 服务失败重启，WSL 重启后从相同 output identity 和最后一条完整预测续跑。
- 持久化边界：`loginctl show-user kieran` 当前为 `Linger=no`，服务仍 active 且用户有活动会话。无密码 sudo 启用 linger 失败（需要本机 sudo 凭据）；若所有 WSL 会话退出，服务可能暂停到下次登录，但逐题 fsync 保留已完成结果并支持续跑。已向用户说明并询问是否在 WSL 启用 `sudo loginctl enable-linger kieran`。
- 队列于 2026-12-07 19:23 CST 启动。首个全量 job TF-CL Trie 于 21:16 CST 完成：10,000/10,000 行，EM=90.55%、in-list=100%、均值解码 0.582 秒/题、墙钟 6,107.54 秒；逐题与原测试集的 ID、question、gold、十候选顺序全量一致。队列随后自动进入 TF-CL Rerank；截至 21:17 campaign 为 completed=1、running=1、pending=23，服务重启数为0。
- TF-CL Rerank 在模型加载时短暂经历 WSL 文件 I/O 等待，未发生 OOM；21:20 恢复为运行态，Rerank heartbeat 已完成 1/10,000 题，peak allocated 14.53 GiB、in-list=100%。观察到等待后继续轮询原进程，没有重启或丢弃结果。
- 21:25 CST 复核：systemd campaign 仍 active、NRestarts=0；TF-CL Rerank 已完成 200/10,000 题，peak allocated 14.54 GiB，当前 in-list=100%，逐题预测持续落盘。首个 10,000 题 Trie 的题目与候选核验已完成。按历史吞吐，剩余约 20 个新 job 仍需约 40 GPU 小时；这是持续单卡串行队列，当前没有 OOM 或结果损坏信号。
- 21:31 CST 再核：同一 TF-CL Rerank 进程仍运行、NRestarts=0；最新 heartbeat 为 500/10,000、in-list=100%、peak allocated 14.55 GiB，逐题文件为 510 行且持续落盘。GPU 利用率约 94%，未见 OOM。
- 21:43 CST 更新：TF-CL Rerank heartbeat 到 1,100/10,000，逐题文件 1,139 行并持续增长；campaign 完成项 1 个、当前运行 1 个、失败 0 个，服务 NRestarts=0。此前核验至 997 行通过；剩余估算约 48–50 GPU 小时。
- 21:47 CST cohort 增量核验：完整前缀扩至 1,287 行，与原测试集的题目 ID、题面、gold、10 个候选和顺序逐行一致；没有重复 ID、JSONL 坏行或 in-list 违规。复核后输出文件增至 1,294 行，heartbeat 为 1,200/10,000，service NRestarts=0。
- 21:49 CST 更新：TF-CL Rerank heartbeat 到 1,400/10,000，逐题文件 1,431 行；worker 持续运行、GPU 正常、service NRestarts=0，campaign 无失败 job。
- 21:57 CST 更新：TF-CL Rerank heartbeat 到 1,800/10,000，逐题文件 1,810 行；service active、NRestarts=0、campaign 无失败 job。上次 cohort audit 至 1,486 行全通过。
- 22:00 CST 更新：TF-CL Rerank heartbeat 到 2,000/10,000，service active、NRestarts=0；GPU 利用率约60%，峰值分配14.55 GiB。对该 job 前2,000行重新逐题比对原测试文件，question ID、题面、gold、十候选及顺序全部一致，重复ID=0、in-list=100%；检查时逐题文件已增至2,046行。按本轮实测吞吐，当前 Rerank 还需约3小时；其后约19个新job（10个Trie、9个Rerank）合计约49–50 GPU小时，整批估计还需约52–53 GPU小时；这是按当前Rerank速度外推，后续job间会有波动。`/home` 余718 GB，E盘余13 GB；结果写入`/home`，没有清理模型或论文归档。没有 OOM 或结果损坏迹象。
- 22:05 CST 增量复核：同一 TF-CL Rerank 心跳到2,200/10,000、逐题文件2,242行；前2,200行逐题 cohort 核对通过，question ID/题面/gold/候选内容及顺序无差异、重复ID=0、in-list=100%。systemd服务仍active、NRestarts=0，campaign无失败任务。
- 22:09 CST 增量复核：TF-CL Rerank heartbeat 到2,400/10,000，逐题文件2,443行；前2,400行与原测试 cohort 的question ID、题面、gold、候选内容和顺序全部匹配，重复ID=0、in-list=100%。单卡服务持续运行，NRestarts=0，worker日志推进到2,400，无失败任务。
- 22:11 CST 增量复核：TF-CL Rerank heartbeat 到2,500/10,000，逐题文件2,549行；前2,500行逐题 cohort 检查全部通过，重复ID=0、in-list=100%。worker日志推进到2,500；systemd服务active，无重启。
- 22:13 CST 增量复核：TF-CL Rerank heartbeat 到2,600/10,000，逐题文件2,662行；前2,600行的ID、题面、gold、候选及顺序全部匹配，重复ID=0、in-list=100%。GPU利用率85%、显存17.1/24 GiB；systemd服务active，无重启。盘点campaign仅69 MB，`/home`余718 GB、E盘余13 GB；E盘模型缓存31 GB与归档artifacts 73 GB均为必要研究资产，未发现`.tmp`、`.partial`或core文件，故不删档。
- 22:15 CST 增量复核：TF-CL Rerank heartbeat 到2,700/10,000，逐题文件2,730行；前2,700行与原测试的question ID、题面、gold、候选列表及顺序全部匹配，重复ID=0、in-list=100%。服务active、NRestarts=0，日志已记录2,700，无失败任务。
- 22:17 CST 增量复核：TF-CL Rerank heartbeat 到2,800/10,000，逐题文件2,841行；前2,800行逐题 cohort 全部匹配、重复ID=0、in-list=100%。服务active，日志推进到2,800，显存峰值仍为14.55 GiB。
- 22:19 CST 增量复核：TF-CL Rerank heartbeat 到2,900/10,000，逐题文件2,948行；前2,900行的ID、题面、gold、候选及顺序均通过核对，重复ID=0、in-list=100%。服务active，NRestarts=0，日志与心跳一致，无失败任务。
- 22:21 CST 整千检查点：TF-CL Rerank heartbeat 到3,000/10,000，逐题文件3,022行；前3,000行逐题比对测试cohort通过，ID、题面、gold、候选内容/顺序无差异，重复ID=0、in-list=100%。systemd服务active，NRestarts=0，日志推进到3,000。
- 22:23 CST 增量复核：TF-CL Rerank heartbeat 到3,100/10,000，逐题文件3,123行；前3,100行cohort核对全部通过，重复ID=0、in-list=100%。heartbeat中途EM=94.13%仅为部分进度统计，不作为完整测试结果；服务active、日志推进到3,100。
- 22:24 CST 增量复核：TF-CL Rerank heartbeat 到3,200/10,000，逐题文件3,209行；前3,200行question ID、题面、gold和候选顺序无错配，重复ID=0、in-list=100%。systemd服务仍active、NRestarts=0。
- 22:26 CST 增量复核：TF-CL Rerank heartbeat 到3,300/10,000，逐题文件3,307行；前3,300行与原测试 cohort 的题目、gold、候选内容及顺序全部一致，重复ID=0、in-list=100%。服务active，worker日志同步推进到3,300，无失败。
- 22:28 CST 增量复核：TF-CL Rerank heartbeat 到3,400/10,000，逐题文件3,410行；前3,400行cohort核对通过，question ID、题面、gold和候选顺序一致，重复ID=0、in-list=100%。服务active、NRestarts=0，日志已推进到3,400。
- 22:30 CST 增量复核：TF-CL Rerank heartbeat 到3,500/10,000，逐题文件3,511行；前3,500行与原测试cohort逐项一致，重复ID=0、in-list=100%。服务active，日志同步到3,500，未见重启或失败。
- 22:32 CST 增量复核：TF-CL Rerank heartbeat 到3,600/10,000，逐题文件3,612行；前3,600行题目ID/题面/gold/候选内容和顺序全部一致，重复ID=0、in-list=100%。服务active，日志推进到3,600，peak allocated仍为14.55 GiB。
- 22:34 CST 增量复核：TF-CL Rerank heartbeat 到3,700/10,000，逐题文件3,707行；前3,700行cohort核对通过，重复ID=0、in-list=100%。systemd服务active、NRestarts=0，worker日志同步推进，无失败。
- 22:36 CST 增量复核：TF-CL Rerank heartbeat 到3,800/10,000，逐题文件3,803行；前3,800行与原测试cohort逐项匹配，重复ID=0、in-list=100%。服务active，日志与heartbeat推进一致，未见错误。
- 22:38 CST 增量复核：TF-CL Rerank heartbeat 到3,900/10,000，逐题文件3,901行；前3,900行题目、gold、候选内容与顺序匹配，重复ID=0、in-list=100%。运行中EM=94.08%仅为部分统计，最终值等summary完成后报告；服务active、无失败。
- 22:40 CST 整千检查点：TF-CL Rerank heartbeat 到4,000/10,000，逐题文件4,023行；前4,000行题目ID、题面、gold、候选内容与顺序全部匹配，重复ID=0、in-list=100%。服务active、NRestarts=0，日志同步到4,000。
- 22:42 CST 增量复核：TF-CL Rerank heartbeat 到4,100/10,000，逐题文件4,125行；前4,100行与测试cohort对齐，重复ID=0、in-list=100%。systemd服务active，日志同步推进到4,100，未见失败。
- 22:44 CST 增量复核：TF-CL Rerank heartbeat 到4,200/10,000，逐题文件4,225行；前4,200行逐题比对测试cohort通过，重复ID=0、in-list=100%。worker日志同步到4,200，systemd服务active、NRestarts=0。
- 22:46 CST 增量复核：TF-CL Rerank heartbeat 到4,300/10,000，逐题文件4,311行；前4,300行逐项核对question ID、题面、gold、候选列表/顺序通过，重复ID=0、in-list=100%。服务active、NRestarts=0，日志与心跳一致。

- 22:48 CST 增量复核：TF-CL Rerank heartbeat 到4,400/10,000，逐题文件4,411行；前4,400行question ID、题面、gold和候选顺序匹配，重复ID=0、in-list=100%。服务active，日志同步到4,400，无错误信号。
- 22:50 CST 增量复核：TF-CL Rerank heartbeat 到4,500/10,000，逐题文件4,527行；前4,500行cohort核验通过，重复ID=0、in-list=100%。中途EM=94.02%为部分统计，不作最终结果；服务active，worker日志同步到4,500。
- 22:52 CST 增量复核：TF-CL Rerank heartbeat 到4,600/10,000，逐题文件4,632行；前4,600行question ID、题面、gold、候选及顺序全匹配，重复ID=0、in-list=100%。服务active，worker日志推进到4,600，未见错误。
- 22:54 CST 增量复核：TF-CL Rerank heartbeat 到4,700/10,000，逐题文件4,720行；前4,700行题目ID、题面、gold、候选内容/顺序均匹配，重复ID=0、in-list=100%。服务active、NRestarts=0，日志同步到4,700。
- 22:56 CST 增量复核：TF-CL Rerank heartbeat 到4,800/10,000，逐题文件4,821行；前4,800行与测试cohort的ID、题面、gold、候选及顺序逐项一致，重复ID=0、in-list=100%。systemd服务active，日志同步到4,800。
- 22:58 CST 增量复核：TF-CL Rerank heartbeat 到4,900/10,000，逐题文件4,911行；前4,900行cohort核对通过，重复ID=0、in-list=100%。服务active，日志与heartbeat均到4,900。
- 22:59 CST 半程检查点：TF-CL Rerank heartbeat 到5,000/10,000，逐题文件5,001行；前5,000行逐题比对题目ID、题面、gold、候选列表/顺序全部一致，重复ID=0、in-list=100%。systemd active、NRestarts=0，日志同步到5,000。
- 23:01 CST 增量复核：TF-CL Rerank heartbeat 到5,100/10,000，逐题文件5,111行；前5,100行cohort核验通过，重复ID=0、in-list=100%。服务active，日志同步到5,100，无失败信号。
- 23:03 CST 增量复核：TF-CL Rerank heartbeat 到5,200/10,000，逐题文件5,209行；前5,200行题目、gold、候选及顺序逐项匹配，重复ID=0、in-list=100%。服务active、NRestarts=0，日志同步推进到5,200。
- 23:05 CST 增量复核：TF-CL Rerank heartbeat 到5,300/10,000，逐题文件5,309行；前5,300行与原测试cohort逐题一致，重复ID=0、in-list=100%。systemd服务active，日志同步到5,300，无失败任务。
- 23:08 CST 增量复核：TF-CL Rerank heartbeat 到5,400/10,000，逐题文件5,435行；前5,400行question ID、题面、gold、候选内容/顺序均一致，重复ID=0、in-list=100%。服务active、NRestarts=0，日志同步到5,400。
- 23:10 CST 增量复核：TF-CL Rerank heartbeat 到5,500/10,000，逐题文件5,539行；前5,500行question ID、题面、gold、候选列表/顺序匹配，重复ID=0、in-list=100%。服务active，日志同步到5,500。
- 23:11 CST 增量复核：TF-CL Rerank heartbeat 到5,600/10,000，逐题文件5,632行；前5,600行cohort逐项一致，重复ID=0、in-list=100%。服务active、NRestarts=0，日志推进到5,600。
- 23:13 CST 增量复核：TF-CL Rerank heartbeat 到5,700/10,000，逐题文件5,730行；前5,700行ID、题面、gold、候选及顺序逐项匹配，重复ID=0、in-list=100%。systemd服务active，日志同步到5,700。
- 23:15 CST 增量复核：TF-CL Rerank heartbeat 到5,800/10,000，逐题文件5,818行；前5,800行cohort核对通过，重复ID=0、in-list=100%。服务active、NRestarts=0，日志推进到5,800。
- 23:17 CST 增量复核：TF-CL Rerank heartbeat 到5,900/10,000，逐题文件5,918行；前5,900行题目、gold、候选及顺序全部匹配，重复ID=0、in-list=100%。服务active，日志同步推进，无失败任务。
- 23:19 CST 整千检查点：TF-CL Rerank heartbeat 到6,000/10,000，逐题文件6,006行；前6,000行question ID、题面、gold、候选内容/顺序全部匹配，重复ID=0、in-list=100%。服务active、NRestarts=0，日志推进到6,000。
- 23:21 CST 增量复核：TF-CL Rerank heartbeat 到6,100/10,000，逐题文件6,110行；前6,100行逐题cohort核对通过，重复ID=0、in-list=100%。systemd服务active，日志同步到6,100。
- 23:23 CST 增量复核：TF-CL Rerank heartbeat 到6,200/10,000，逐题文件6,221行；前6,200行ID、题面、gold、候选及顺序无错配，重复ID=0、in-list=100%。服务active、NRestarts=0，日志同步到6,200。
- 23:24 CST 增量复核：TF-CL Rerank heartbeat 到6,300/10,000，逐题文件6,313行；前6,300行cohort核对通过，重复ID=0、in-list=100%。服务active，日志同步推进到6,300，无失败迹象。
- 23:26 CST 增量复核：TF-CL Rerank heartbeat 到6,400/10,000，逐题文件6,418行；前6,400行题目ID、题面、gold、候选列表/顺序全部匹配，重复ID=0、in-list=100%。服务active、NRestarts=0，日志推进到6,400。
- 23:28 CST 增量复核：TF-CL Rerank heartbeat 到6,500/10,000，逐题文件6,506行；前6,500行ID、题面、gold、候选列表及顺序匹配，重复ID=0、in-list=100%。服务active、NRestarts=0，日志同步到6,500。
- 23:30 CST 增量复核：TF-CL Rerank heartbeat 到6,600/10,000，逐题文件6,616行；前6,600行cohort逐题匹配，重复ID=0、in-list=100%。服务active，worker日志同步到6,600。
- 23:32 CST 增量复核：TF-CL Rerank heartbeat 到6,700/10,000，逐题文件6,712行；前6,700行question ID、题面、gold、候选内容及顺序匹配，重复ID=0、in-list=100%。服务active，日志同步到6,700。
- 23:34 CST 增量复核：TF-CL Rerank heartbeat 到6,800/10,000，逐题文件6,802行；前6,800行逐题cohort核对通过，重复ID=0、in-list=100%。服务active、NRestarts=0，日志同步到6,800。

## 推理中断与恢复记录（2026-12-08 19:14 CST 核验）

- SimPO listwise Trie 首次运行于 02:05 CST 在约 8,700/10,000 题触发 CUDA illegal memory access；GPU上下文清理也报同一异步错误。systemd 自动重启一次，02:09 CST 同一 job 从逐题落盘结果恢复，最终生成 10,000 行、count=10,000 的 summary，in-list=100%。没有发生 OOM；最终汇总仍会校验唯一 qid、公共测试顺序、题面、gold、十候选和顺序。
- 恢复 job 的 predictions.jsonl 独立全量复核通过：10,000行、唯一qid=10,000、qid顺序匹配公共测试集、question/gold/十候选及顺序逐题匹配、in-list=100%，identity adapter SHA256 与 summary 一致。CPU离线重建评测 prompt 长度后，失败时下一批（qid 8700、8701）为218/195 tokens；全测试集prompt范围162–242、p95=203，非最长上下文，故尚不能将单次SDPA illegal access归因于单纯超长输入。恢复后 summary 的 wall_seconds_including_load_and_io（800.26秒）只覆盖恢复进程，不代表首次失败前的总墙钟；不得用作该 job 全程耗时。每题 decode_seconds 随逐题记录保存，mean_seconds_per_question=0.5259秒由完整10,000行重新汇总。此 CUDA 错误目前仅观察到一次；服务与剩余队列继续运行。

## 比较边界与停止条件

- 9 个 adapter 的测试问题顺序、候选列表和 tokenizer 版本保持不变；跨种子推断以三次训练运行为统计单位，不能把 30,000 道 query 当作独立训练重复。
- 每个 job 写入 `identity.json`、逐题预测、heartbeat 和 `summary.json`。campaign 全部结束后，将 Phase 1 指标和九 adapter 的每种子结果、均值/标准差及保守的配对统计写回此 artifact 与 paper experiment matrix。
- 如 tokenization seam mismatch 非零，先停后续 Llama 机制解释并修复后重跑 Llama Trie；本计划不启动 Phase 2 训练。

## 进度记录（2026-12-07 23:50 CST）

- TF-CL rerank 正在运行；逐题文件已写入至少 7,706/10,000。对当时完整行前缀逐条核验了 qid 顺序、问题、gold、10 个候选及响应归属：全部与公共测试 cohort 一致，唯一 qid 7,706 个，in-list 100.00%；前缀 EM 93.99% 仅作过程监控，不作为最终结果。
- 本次单卡实测使总队列估时修正为约 40 小时剩余；预计当前 rerank 约 45 分钟完成，随后依顺序执行尚缺的候选损失和跨种子推理。已有四个 seed=2026 Full/Random9 Trie/Rerank 结果可复用，M=30 Rerank 也已归档，不重复计入新推理。
- Llama tokenizer 抽检和 M=30 全合法池均匀底项审计已完成，结论与前述记录一致；在全部推理汇总和论文矩阵写回前，本阶段仍标记为进行中。

## 进度记录（2026-12-08 00:38 CST）

- TF-CL seed2026 Trie/Rerank 两种模式均完成。Trie EM=90.55%、in-list=100%；Rerank H@1=93.75%、MRR=96.6130%、H@3=99.59%、平均 gold margin=0.505135、总耗时10,828.83秒。
- Rerank 的10,000行已逐题校验：adapter/checkpoint identity 与 campaign 一致，qid唯一且顺序不变，question/gold/candidate list 与公共测试集逐行一致，in-list全部为真。结果有效，可进入最终Phase 1表；其他方法仍在队列中，不作横向完整结论。
- Runner 已进入 SimPO listwise Trie；campaign 完成2/25项（其中既有可复用结果将在到达时核验并跳过），最终收尾服务继续等待全队列完成。

## 最终完成记录（2026-12-08）

- Campaign status：25/25 jobs completed；25组逐题结果全部通过 cohort、候选清单、qid唯一性和in-list核验。
- 指标、均值/SD、训练种子配对检验及审计边界见 `artifacts/fb_inference_audit_20261207/RESULTS.md`、`multiseed_inference_stats.json` 和论文矩阵；三种子推断以训练运行作单位。
- 全程未启动Phase 2训练；直接EM与受约束Trie、序列重排是不同推理口径，分别报告。
