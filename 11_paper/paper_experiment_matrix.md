# SC-CL experiment matrix

2026-12-08推理后续核查完成：Llama Full 的20条错例抽检与200次tokenizer续接检查为0边界错位；M=30 的ρ=1/3均匀底项覆盖完整P_q，仅读取Top-30违例分数（93,270/724,397，减少87.12%）。Phase 1 指标：Full Direct/Trie/H@1/MRR/H@3=89.88/92.43/94.85/97.25/99.75%; TF-CL Direct/Trie/H@1/MRR/H@3=87.73/90.55/93.75/96.61/99.59%; SimPO listwise Direct/Trie/H@1/MRR/H@3=85.26/86.69/90.70/94.85/99.01%; Hard-pairwise SimPO Direct/Trie/H@1/MRR/H@3=87.05/91.69/95.34/97.42/99.59%; M=30 Direct/Trie/H@1/MRR/H@3=87.43/91.47/94.98/97.24/99.52%。三臂九 adapter 的 Direct/Trie/Rerank 均值±SD：full: Direct 88.35±1.85, Trie 90.35±2.36, Rerank H@1 93.74±1.29, MRR 96.58±0.78; random9: Direct 84.96±3.37, Trie 89.80±0.55, Rerank H@1 94.20±0.98, MRR 96.85±0.53; generation_only: Direct 86.09±2.84, Trie 90.56±1.92, Rerank H@1 93.80±1.18, MRR 96.58±0.67。三次训练种子是跨运行统计单位（n=3）；不能将每种子10,000道题当成独立训练重复。完整指标及配对检验见`artifacts/fb_inference_audit_20261207/RESULTS.md`。

2026-11-27当前展示更新：依据新一轮评审补证任务，恢复Full诱导逐题频率桶配额Random-9至正文结果表及附录，包含FB/NELL/WN、宏平均、频率切片及全部配对差异。下方2026-11-26的排除展示记录为历史状态；原始实测及训练配置未改。新增补证队列与结果见artifacts/review_followup_20261126/。

## 历史论文展示状态（2026-11-26）

仅调整展示：Qwen2.5-7B 的FB15K237-2、NELL23K、WN18RR中，Full诱导逐题频率桶配额匹配Random-9不进入正文或附录。已完成实测状态、原始数值、日志、配置和审计均保留；下方历史矩阵行不改写为未运行或删除。

当前展示保留Full、均匀随机、FB两个单信号分支及独立全局训练边频次比例规则。FB来源表为五行、排名表为三行；NELL/WN各展示Full与Uniform。频次切片和宏平均仅筛选原有已测方法，未生成新训练结果。原图另存，论文引用独立展示版。独立频次规则只检验指数1全局PPS，不排除其他频率解释，也不证明结构独立因果收益。

详细展示字段见同名JSON的`manuscript_presentation`与各实验`paper_display`；本次验证和修改清单见`artifacts/manuscript_presentation_20261126/`。以下为保留的实测与计划记录，不能据其历史“已进入正文”字样覆盖上述当前展示状态。

## 历史实测与计划矩阵（保留原记录）

2026-11-11更新`SC_CTRL_FREQONLY_FB`：FB独立train边频次比例无放回采样已完成，seed2026、K9、32/120；直接EM70.57%、同原十选项H@1=87.01%、MRR=92.1324%。该指数1全局频次规则低于Full和Uniform，只支持对该具体规则的结论。结果、逐题配对与构库审计见`artifacts/fb_frequency_only_control_seed2026/`；计划见`../08_experiments/Hard_Negative_Contrastive_GRIP/docs/fb_frequency_only_control/PLAN.md`。`section_id=experiments`、`paper_role=claim-carrying`、`claim_links=[C2]`，已进入主文三张表与附录复现设置。

2026-11-10当前状态：NELL/WN三来源完整结果已写入正文表`tab:cross-dataset-sources`及附录配对表`tab:cross-source-pairs`；WN为历史候选池条件下的单种子探索性证据。

2026-10-30 本轮验收调整：按用户要求，先完成 NELL23K、FB15K237-2、CoDEx-M
三个数据集的单 seed=2026 涨点；Stage 1 固定复用，超参数只搜索 Stage 2。
多 seed 统计暂缓。本轮后台队列和验证配置见
`08_experiments/Hard_Negative_Contrastive_GRIP/results/hpo/stage2_three_dataset_20261030/campaign_contract.json`；
排队或验证集提升不计为新的完整测试实测结论。

本矩阵把关键评审问题映射到可执行实验。当前状态不是“全部 preset”：NELL23K 已有
seed=2026 的可审计 SC-CL 实测，FB15K237-2 已有当前SC-CL完整测试，以及固定配置Random/Profile/Violation组件对照、Full配额匹配及独立频次比例控制。本文范围限定为知识图谱关系候选排序；CLEGR 的图级问答不纳入当前方法
或实验矩阵。WN18RR已完成三来源完整直接解码与原11选项重排；未对控制独立调参，历史池核验和B1复现问题仍保留。主数据矩阵为 NELL23K、FB15K237-2、WN18RR 和 CoDEx-M；canonical FB、YAGO3-10、CoDEx-S/L 暂缓。
`local-ready` 表示输入资产已盘点，不表示模型已经运行；`needs-conversion` 表示还需要数据转换、关系文本映射和 adapter/wiring 检查。

| ID | 审稿问题 | 目的 | 数据 | 方法/控制 | 状态 | 主要输出 |
|---|---|---|---|---|---|---|
| SC_SAMPLER_SIGNALS_FOUR_DATASETS | C2/C8解释边界 | 核验实际采样行为及异质性 | NELL/CoDEx/FB/WN | 冻结Full/已有实际控制/解析Uniform，FB单信号 | observed-descriptive；八页图已生成，未插入正文 | 题内百分位、联合富集、逐题差异，见artifacts/sampling_diagnostics_seed2026 |
| SC_MAIN_CORE_NELL | R1/R6 | 核心主效果 | NELL23K | B1 / Random-9 / Freq-Random-9 / SC-CL-9 | observed-single-seed；三来源完整直接/排序已完成，组件控制待补 | EM, OOV, MRR, H@1/3/10, NLL |
| SC_MAIN_CORE_FB | R1/R6 | 核心跨图验证 | FB15K237-2 | 同上 | observed-single-seed；Random/单信号/配额匹配及三模型完整重排已完成 | 同上 |
| SC_MAIN_WN18RR | R2 | 标准小关系集迁移 | WN18RR | B1 / Random-9 / SC-CL-9 | exploratory single-seed three-source direct/ranking completed; historical-pool conditional | EM, MRR, Hits, false-negative audit |
| SC_MAIN_CODEX_M | R2/R3/R7 | 中规模跨图关系候选排序 | CoDEx-M | B1 / Random-9 / SC-CL-9；同一关系候选协议 | observed-single-seed SC-CL/B1 direct decoding；Full参考排序复核完成（H@1 96.72/MRR 98.22/H@3 99.74）；Random-9训练中，Full逐题频率桶匹配组待运行 | EM, MRR, Hits, candidate audit |
| SC_FUTURE_FB_CANON | R2 | canonical FB 控制 | FB15K-237 | 同上；不与 FB15K237-2 合并 | deferred | MRR, Hits, EM |
| SC_FUTURE_YAGO | R2/R7 | 大规模迁移与成本 | YAGO3-10 | B1 / Random-9 / SC-CL-9 | deferred | MRR, Hits, wall-clock |
| SC_FUTURE_CODEX_S | R2/R3 | 可选小规模补充 | CoDEx-S | 单独转换与关系候选协议 | deferred | MRR, candidate audit |
| SC_FUTURE_CODEX_L | R2/R7 | 可选大规模压力测 | CoDEx-L | B1 / Random-9 / SC-CL-9 | optional, deferred | cost, MRR, coverage |
| SC_FB_MATCHED_RERANK | R1/C2 | 直接EM接近时完整候选排序是否也接近 | FB15K237-2 | 既有Full/Full配额匹配/Uniform三权重 | observed 2026-11-07 06:35；Full/配额匹配/Uniform H@1=94.85/94.72/93.68，MRR=97.249940/97.151651/96.572242；Full−配额匹配净13题 | H@1/MRR/H@3、十候选分数/长度、配对rank、频率分组；完成三组后停止 |
| SC_CTRL_SOURCES_NELL23K | R2/R4/C2 | 频率配额解释的跨图检验 | NELL23K | 复用Full / 新Uniform-9 / 新Full配额匹配-9 | completed；Full/Uniform/配额直接87.80/87.17/87.54，H@1为90.33/90.17/90.63；早期Random8/16/24状态丢失限制保留 | 固定32/240、原十选项；三方法直接EM/排序、配对和所有带符号差值 |
| SC_CTRL_SOURCES_WN18RR | R2/R4/C2 | 小关系集合、近穷举负例时的边界 | WN18RR | 复用Full / 新Uniform-9 / 新Full配额匹配-9 | completed exploratory；Full/Uniform/配额直接86.89/74.98/78.40，H@1为88.42/76.99/80.34；55题未核实与B1差异保留 | 固定125/125、原11选项；三方法直接EM/排序、候选重叠/强制槽及所有差值 |
| SC_CTRL_RANDOM | R1/C2 | 固定配置下候选来源对照 | FB与NELL已完成；WN另列探索性来源控制 | Random-9 + 同一InfoNCE / SC-CL-9 | observed-single-seed, fixed configuration, 2026-11-05；SC-CL89.90%/Random86.48%，+3.42pp | 10,000题完整直接解码EM、配对553/211/净342、配置及过程审计；见artifacts/fb_random9_control_seed2026 |
| SC_CTRL_FREQMATCH | R4/C2 | 检验频率桶匹配能否复现Full表现 | FB与NELL已完成；WN另列探索性来源控制 | frequency-bin-matched Random-9 / Full / Uniform Random | observed 2026-11-06，频率桶匹配随机89.83%；Full89.90%，差+0.07pp/净7；相对均匀随机+3.35pp；频率解释未排除 | 固定32/120步、一次完整测试；六来源表保留旧五组及独立频率比例组；不隔离结构机制 |
| SC_CTRL_FREQONLY_FB | R1/R4/C2 | 独立全局训练频率采样能否复现Full | FB15K237-2 | p(r)∝训练边数，无放回K=9；与Full/配额匹配/Uniform对照 | completed observed single-seed；独立频次组EM70.57%、H@1 87.01%、MRR92.1324%；低于Uniform和Full | 固定32/120步、10,000题直接测试与原十选项重排；指数1单一规则、Full选定配置、无新HPO或重复种子；不能推断结构因果或所有频率规则 |
| SC_CTRL_PROFILE | R1/C2/C5 | 在结构画像基础上检验B1违例项增量 | 本轮FB15K237-2；NELL暂缓 | Full / Profile-only；与Violation-only、Random组成四行表 | observed 2026-11-06，Profile84.89%；Full−Profile+5.01pp，Profile−Random−1.59pp | 单seed固定32步、完整测试EM、配对差、四方法逐题CSV和来源审计 |
| SC_CTRL_VIOLATION | R1/C2/C4 | 在B1违例度基础上检验结构项增量 | 本轮FB15K237-2；NELL暂缓 | Full SC-CL-9 / Violation-only-9；复用Random-9 | observed 2026-11-06，Violation87.09%；Full−Violation+2.81pp，Violation−Random+0.61pp | 固定32步、同10,000题直接解码EM、Full−Violation配对差、三方法表及过程审计 |
| SC_CTRL_SANS | R1/R4 | 结构负采样参考 | NELL/FB | SANS-style structural control | optional | MRR, H@10 |
| SC_AUX_ERROR | R1 | 错误记忆辅助对照 | NELL/FB | ErrorMemory-9 | implemented-not-run | MRR, EM |
| SC_ABL_UNIFORM | R5 | 均匀下限消融 | NELL | rho=0 | planned | MRR, valid rate |
| SC_ABL_FILTER | R3/R8 | 过滤必要性 | NELL | remove train-known filter | planned-risk | collision, MRR |
| SC_ABL_INFO_NCE | R6 | 候选损失副作用 | NELL/FB | B1 vs no/with InfoNCE | planned | EM, OOV, NLL |
| SC_SENS_K | R5/C7 | Full训练负例数量的排序敏感性 | FB15K237-2 | K=3/9/15；K9复用 | observed-single-seed completed 2026-11-08 00:40；H@1=95.28/94.85/95.03，MRR=97.410075/97.249940/97.318119，H@3=99.63/99.75/99.63 | 三点、配对、完整检查点和成本范围；H@1跨度0.43pp，不认定最优K |
| SC_SENS_RHO | R5 | mixture floor 敏感性 | NELL | rho=0/1/3/2/3 | planned | MRR, audit |
| SC_SENS_TAU | R5 | utility 温度敏感性 | NELL | tau=0.10/0.25/0.50 | planned | MRR, entropy |
| SC_AUDIT_LEAK | R3/R8 | split/wiring 硬门 | NELL/FB | train-only, known-pair, K=9 | observed implementation/run audit（NELL及FB train-only bank和wiring）；完整持出重叠审计另列 | pass/fail, manifest |
| SC_AUDIT_FALSE_NEG | R3 | 开放世界风险 | NELL/FB/WN/CoDEx-M | heldout positive overlap + train-known audit; CoDEx hard negatives separate | planned | train collision, heldout overlap, unresolved OWA |
| SC_SLICE_ARITY | R4/R6 | 一对多/多对一失败切片 | NELL/FB | degree/arity bins | planned | n, MRR, H@10, EM |
| SC_SLICE_FREQUENCY | R4/C2/C6 | 总体净差是否掩盖频率层级间抵消 | FB15K237-2 | 五方法，重点Full/Full配额匹配 | observed CPU-only，train边界215/689；净变化低−17/中+1/高+23；无低频优势 | 10,000题、215关系、micro/macro、348/341配对重算；主文及附录表 |
| SC_DIST_SAMPLING_FOUR_DATASETS | C2/C8 | 比较原图、QA与实际采样分布 | NELL/CoDEx/FB/WN | 原始train / Full / 已有控制 / 合法池均匀解析参考 | completed descriptive seed2026；四张附录图已插入，FB图追加独立频次PPS的边缘分布 | JS/TV/Wasserstein、频率桶、条件矩阵；PPS频次分布来自新完成bank；CoDEx控制缺失与WN55题限制保留 |
| SC_SLICE_SPARSE | R4 | 结构稀疏切片 | NELL/FB | profile sparsity bins | planned | n, margin, MRR |
| SC_STAT_SEEDS | R5 | 随机稳定性 | NELL/FB: 5 seeds; WN/CoDEx-M: >=3, preferably 5 | seeds 2026--2030 where run | planned | mean/std, paired CI |
| SC_COST | R7 | 资源—收益 | NELL/FB/WN/CoDEx-M | bank/scoring/training profiling | partial-observed（NELL） | wall-clock, memory, tokens |
| SC_EXT_BASELINES | R1/R2 | 外部定位 | 标准迁移集 | RotatE/ComplEx/ConvE/SimKGC | optional | filtered metrics, separate table |

固定主协议：训练负例数 K=9（FB另有已声明K敏感性）；原评估选项NELL/FB/CoDEx为10，WN为11，二者不能混淆；rho=1/3；alpha=beta=1；tau_s=0.25；
lambda_candidate按运行报告（FB/NELL获选0.11229874、WN0.25，历史NELL1.0）；bank 在 Stage 2 前冻结；训练 bank 候选只来自 train vocabulary；
valid/test 不参与训练 bank 采样。主效果只在 matched budget 下解释，外部基线不与生成式
GRIP 指标直接排名。

CoDEx-M 官方 valid/test 硬负例通过替换实体构造，保留作独立三元组分类审计；它们不等价于固定 `(h,t)` 后替换关系的候选负例，也不作为关系候选真值标签。CoDEx-M 主实验使用完整官方正例 split 和 train-only 关系候选过滤。

## 范围决策：CLEGR 不纳入当前论文

CLEGR-Facts/Reasoning 是图级问答任务，答案空间包含不同类型的实体、数值、布尔值和列表；
SC-CL 则在固定实体对上对关系词表采样并优化关系候选排序。二者的反事实单位、候选空间和
主指标不同，故不把 CLEGR 当作 SC-CL 的迁移数据集，也不报告“SC-CL 在 CLEGR 上效果不好”。
用户报告的异机 CLEGR 结果（相对原论文高 `0.415`）仅保留在内部结果状态作为未经核验的
旁支记录，不进入本文论证、实验矩阵或结果表。若未来研究 CLEGR，需另行定义图编辑、答案
验算及 Judge Accuracy 协议，作为独立方法项目处理。

2026-11-06写回：SC_CTRL_PROFILE与SC_CTRL_VIOLATION均为`section_id=experiments`、`paper_role=claim-carrying`，对应C2/C4/C5，展示为主文组件消融表；`item_id`同实验ID，四行结果见`artifacts/fb_component_ablation_seed2026/`。现有Full获选配置、单seed、464条QA修复及测试历史均保留；两个单信号无新全量验证。下一步写作，不追加训练。

2026-11-06频率对照完成写回：`SC_CTRL_FREQMATCH`对应C2，主文五行候选来源表（`section_id=experiments`，`paper_role=claim-carrying`）。Full−频率匹配随机仅+0.07pp，当前缺乏其超出Full诱导频率桶分布的额外收益证据；该近零结果收窄C2，不修改原有实测值。桶配额来自Full，不能把本组当作独立通用频率采样器或统计等效证明。下一步写作，停止GPU实验。

历史执行安排（2026-11-07，已被上方完成结果覆盖）见`EXPERIMENT_ROADMAP.md`：按11月7日用户授权，独立守护在P0三模型重排完成后自动接K3→K15，仅两个新增训练组；NELL暂缓。K9复用且新K仅完整重排，暂无新K性能。

2026-11-07最新来源对照授权覆盖此前NELL暂缓安排：FB K之后自动NELL→WN，新增训练总计4组。WN55道原QA无法核实实体对，保留历史mask并逐项标记，不宣称全部train-pair核验通过。无结果前不增强C2；相关负/零证据不因论文主文取舍而删除。

2026-11-08写作同步：已完成的FB三来源匹配重排与K3/9/15敏感性正式进入主文（tab:fb-rerank、tab:fb-k-sensitivity）；新增analysis章节承担频率分层与K边界解释。C2保持收窄，C7仅为单seed固定配置下的有限范围排序敏感性；NELL/WN运行中对照不纳入新性能结论。当前唯一全文入口main/main.tex与main/build/main.pdf。

## 2026-11-27已完成CPU补证及运行中队列

- 已完成48行配对差值/区间、24项EM/H@1精确检验及Holm；固定模型题目重采样，不替代训练方差。
- 已完成Llama–FB固定/自适应两模型既有评分重算，原rank逐条一致，无分数触发裁剪；改变标签与提示尚未执行。
- 已完成11个训练来源组及四图原测试选项正例重叠的映射标签审计；WN55条训练QA和FB13道测试实体对仍未核验，未命中正例不等于确认负例。
- 已冻结并启动12个GPU阶段，包含既有Llama B1与单信号/CoDEx排名、新FB lambda=0控制。当前状态以运行目录status.json及completed_slices为准，不提前填新性能。
- 每项完成后在根目录实验补充11.27写MD。计划、CPU结果、源SHA、队列合同见artifacts/review_followup_20261126。

## 2026-11-27 审稿关切驱动的方向调整

普通逐题bootstrap/McNemar-Holm、已知正例重叠审计、Llama-FB裁剪/同分评分敏感性均已完成，不重跑。FB Full−逐题配额匹配的直接EM精确McNemar p=0.8192、Holm p=1.0；H@1 p=0.5070、Holm p=1.0；不是等效证明。

当前12阶段GPU队列继续，不打断进行中的Llama–NELL B1直接测试。首批后优先：（1）FB逐题频率桶×冻结B1难度联合匹配Random-9，先做合法替代候选覆盖率预检，再固定Qwen配置训练并评估EM/H@1/MRR/H@3；（2）CoDEx-M在固定Qwen配置下补Random-9与Full诱导配额匹配Random-9来源组；（3）之后分别设计等FLOPs与等验证搜索预算比较，不能把固定配置对照称作等算力。

预算快照：首批剩余约23–35 GPU小时；第二阶段核心包约24–40 GPU小时（若需FB对237关系全量B1评分，额外约48–60小时）；真正等FLOPs/等调参预算另需约40–80小时。以上均为单卡粗估，详细假设见artifacts/review_followup_20261126/RUN_PLAN.md。更多种子、全关系排名、提示泛化和新数据集暂缓。

## 2026-11-27 首批补评测中期状态（14:02 Asia/Shanghai）

首批12阶段已完成7项，当前Qwen–FB Violation-only候选重排约4,000/10,000题。已完成：Llama–NELL B1直接EM82.62%、候选重排H@1/MRR/H@3=82.14/89.32/96.24%；Qwen–FB generation-only（同固定优化设置仅lambda_candidate=0）直接EM86.17%、重排93.93/96.66/99.42%；Qwen–CoDEx-M Full重排96.72/98.22/99.74%；Qwen–FB Profile-only重排94.55/97.06/99.60%。这些均为seed2026单次结果。generation-only低于Full可支持固定设置下候选损失有贡献，不等于等FLOPs或独立机制证明。五个阶段仍在排队/运行，详细记录见artifacts/review_followup_20261126/GPU_PROGRESS_20261127.md与实验补充11.27/GPU01–GPU07。

## 2026-11-28 首批12阶段完成（覆盖上一条中期状态）

12/12阶段全部验证完成，累计各阶段实耗23.066 GPU小时。新增Llama本地B1三数据集完整直接/重排结果：FB EM/H@1/MRR/H@3=64.22/84.55/90.94/97.11；NELL=82.62/82.14/89.32/96.24；CoDEx-M=87.46/87.02/92.47/97.91。对应固定迁移SC-CL的点差均为正，但仍是单种子，不附加显著性结论。Qwen FB同配置lambda=0组为EM86.17、H@1/MRR/H@3=93.93/96.66/99.42，低于Full；支持候选损失在此配置下有贡献，不能称等FLOPs。Qwen CoDEx-M Full重排和FB两个单信号重排指标也已补齐。批次汇总及逐阶段结果见artifacts/review_followup_20261126/GPU_PROGRESS_20261127.md和实验补充11.27。

下一阶段尚未开跑：先做FB频率×冻结B1难度联合匹配支持度预检，再做CoDEx-M Random-9/Full诱导配额来源对照。普通配对统计、已知正例审计、评分CPU复核不重跑；它们已完成且写入正文/附录证据。等FLOPs、等HPO、多种子、全关系词表和prompt稳健性仍未完成。

## 2026-11-28 FB频率×B1难度联合候选预检

预检通过，`SC_REVIEW_FB_FREQ_DIFFICULTY_MATCH_20261127`候选银行可构造，但模型控制尚未训练。训练侧Qwen-B1全关系分数缓存覆盖3,109个listed QA×233个关系；严格`floor(log2(train_edge_count)) × 每题score_gap五分位`保留Full每题联合桶配额时，最多可替换27,267/27,981个候选槽位（97.4483%），高于95%门槛。预先声明的相邻频率桶合并规则未启用。控制组将从同一题同一联合桶中无放回随机化关系身份，按最大可行数排除Full原身份；不能替换的槽位保留Full身份并单独报告。输入、算法和逐题支持统计见`artifacts/review_followup_20261126/frequency_difficulty_support_preflight.json`及[实验补充11.27/07](../实验补充11.27/07_FB频率与冻结B1难度联合匹配预检.md)。本条是训练可行性证据，不是性能结果，不支持任何模型效果结论。
