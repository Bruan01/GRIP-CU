# Results status：必须保留在论文工作区

## 2026-12-08 推理后续核查完成

三次训练种子是跨运行统计单位（n=3）；不能将每种子10,000道题当成独立训练重复。 Phase 1 Direct EM、Trie EM/in-list、Rerank H@1/MRR/H@3、margin 与秒/题，以及 Full/Random-9/Generation-only 三种子九 adapter 指标均已完成同一10,000题测试集核验。

**Phase 1 指标：**

- Full Direct/Trie/H@1/MRR/H@3=89.88/92.43/94.85/97.25/99.75%
- TF-CL Direct/Trie/H@1/MRR/H@3=87.73/90.55/93.75/96.61/99.59%
- SimPO listwise Direct/Trie/H@1/MRR/H@3=85.26/86.69/90.70/94.85/99.01%
- Hard-pairwise SimPO Direct/Trie/H@1/MRR/H@3=87.05/91.69/95.34/97.42/99.59%
- M=30 Direct/Trie/H@1/MRR/H@3=87.43/91.47/94.98/97.24/99.52%

**三臂种子均值 ± 样本标准差：**

- full: Direct 88.35±1.85, Trie 90.35±2.36, Rerank H@1 93.74±1.29, MRR 96.58±0.78
- random9: Direct 84.96±3.37, Trie 89.80±0.55, Rerank H@1 94.20±0.98, MRR 96.85±0.53
- generation_only: Direct 86.09±2.84, Trie 90.56±1.92, Rerank H@1 93.80±1.18, MRR 96.58±0.67

**训练种子配对检验：**

- Full−random9 trie_em_percent: mean +0.55 pp, paired-t p=0.7500, exact-sign p=1.0000
- Full−random9 rerank_h1_percent: mean -0.46 pp, paired-t p=0.6293, exact-sign p=1.0000
- Full−random9 rerank_mrr_percent: mean -0.27 pp, paired-t p=0.6237, exact-sign p=1.0000
- Full−generation_only trie_em_percent: mean -0.21 pp, paired-t p=0.8246, exact-sign p=1.0000
- Full−generation_only rerank_h1_percent: mean -0.06 pp, paired-t p=0.9189, exact-sign p=1.0000
- Full−generation_only rerank_mrr_percent: mean -0.00 pp, paired-t p=0.9995, exact-sign p=1.0000

详细逐种子表、耗时和统计限制见 `artifacts/fb_inference_audit_20261207/RESULTS.md`。 Llama/M=30 审计明细见同目录 JSON；本次未启动 Phase 2 训练。


## 2026-11-11当前状态：FB独立频次比例对照已完成

`SC_CTRL_FREQONLY_FB`使用训练图关系边数成比例、指数1、逐次无放回抽样，未继承Full逐题频率桶或读取结构/B1分数。seed2026、K=9、32步/120步调度；10,000题直接EM为70.57%，同原十选项重排H@1/MRR/H@3为87.01%/92.1324%/96.72%。Full相对该组直接EM高19.33个百分点（纠错2,251、退化318），H@1高7.84个百分点。结果只检验这一规则及此前为Full选定的固定配置；不构成所有频率方法无效或结构因果证据。完整产物见`artifacts/fb_frequency_only_control_seed2026/`，已写入主文六来源表、配对表和排序表及附录复现设置；FB采样分布附图的a/b/d面板也加入该bank，实测JS=0.003215（Full 0.2715），不据此作因果解释。

## 启动时记录（已被上方完成结果覆盖）

2026-11-10新增授权与准备：FB独立频次比例采样组`SC_CTRL_FREQONLY_FB`已完成bank构建与CPU一致性准备，尚无新性能；同seed2026、K9、32/120，随后一次直接测试及完整同十选项重排。该组不继承Full逐题桶配额。固定计划见`../08_experiments/Hard_Negative_Contrastive_GRIP/docs/fb_frequency_only_control/PLAN.md`，运行状态和最终结果见`artifacts/fb_frequency_only_control_seed2026/`。本段是准备时点记录，不将运行中实验标为完成。旧NELL/WN“待完成”描述为历史，两组来源对照实际均已完成。

## 2026-11-10当前状态：NELL与WN来源对照已写入论文

正文`main/sections/experiments.tex`新增跨图来源小节与`tab:cross-dataset-sources`；附录新增WN历史池核验范围及`tab:cross-source-pairs`。NELL/WN均为三来源完整直接解码与原选项重排；没有新训练或选模。

| 数据集 | Full / Uniform / 配额直接EM % | Full / Uniform / 配额H@1 % | 定位 |
|---|---|---|---|
| NELL23K | 87.80 / 87.17 / 87.54 | 90.33 / 90.17 / 90.63 | 当前获选配置来源对照；直接与排序的Full−配额方向相反 |
| WN18RR | 86.89 / 74.98 / 78.40 | 88.42 / 76.99 / 80.34 | 历史候选池条件下的单种子探索性证据 |

来源：`artifacts/{nell23k,wn18rr}_source_controls_seed2026/result.json`及逐题CSV。WN保留55条未核实训练实体对、原11选项、本地B1复现差异；NELL保留Random早期检查点丢失例外。多种子、CoDEx来源控制、NELL组件消融与完整开放世界风险审计仍缺；不把计划写成结果。

## 历史记录（以下为当时状态；待完成描述不覆盖上方当前结果）

更新日期：2026-11-08

2026-11-08更新：FB K敏感性已于00:40完整结束并审计。K3/9/15 H@1=95.28/94.85/95.03%，MRR=97.410075/97.249940/97.318119%，H@3=99.63/99.75/99.63%。单seed、同Full-K9获选配置；H@1跨度0.43pp，随K增加没有单调提升，不认定全局最优K，不外推生成鲁棒性或相对配额控制跨K优势。两组新K全部8/16/24/32权重及状态均在；结果、配对、成本范围和新鲜30000行/300000分数审计见`artifacts/fb_k_sensitivity_seed2026/`。

NELL接续在05:02因保存上限错误停止：请求0被训练入口转成1，已完成Random32的8/16/24检查点被轮转删除，不可恢复。完整32步状态、最终模型、全部训练曲线日志在；14:20按原权重恢复直接测试，无重训。后续三组上限改为5/6/6并真实预检；独立恢复控制器/政策保留原契约SHA及错误现场，守护已恢复NELL→WN。详情见`../08_experiments/Hard_Negative_Contrastive_GRIP/docs/cross_dataset_sources/RETENTION_RECOVERY_20261108.md`。以下保留历史时点。


新增授权队列为FB K3→K15→NELL来源对照→WN来源对照→停止。NELL/WN各新增Uniform与Full配额匹配各一组、复用各自Full；两图四组真实CPU入口预检全部通过，接续守护已部署并等待FB K，无新控制训练或性能。WN保留原11选项，55道历史QA实体对未核实，按原mask做条件对照并披露限制。完整计划见`../08_experiments/Hard_Negative_Contrastive_GRIP/docs/cross_dataset_sources/README.md`。

2026-11-07 06:35，FB三模型完整重排完成：Full H@1/MRR=94.85%/97.249940%，Full配额匹配94.72%/97.151651%，Uniform93.68%/96.572242%。Full−配额匹配仅H@1+0.13pp/净13题、MRR+0.098290pp；排名对照也保持接近，不增强独有机制收益主张。30,000行/300,000候选分数已复核并归档至`artifacts/fb_matched_rerank_seed2026/`。

K3已于06:36自动启动，原实例在首次第8步保存中断，会话丢失且无完整检查点；13:03保留未完成权重、原日志及恢复记录后，按相同冻结配置从Stage1重启并恢复守护。K15尚未开始。重启造成的额外执行开销须保留，不能宣称从第8步续上或将新进程计时当作总GPU成本。

历史部署记录（启动当时状态，当前进度见上）：2026-11-07已部署独立30秒守护：当前FB三模型重排完成并核验后，自动K3训练/完整重排→K15训练/完整重排→三点汇总→停止。K9权重与重排复用；K3/K15各3,109题精确重放与嵌套抽样、12,136 QA真实CPU CLI均通过，尚未开始新K训练，无新K性能。只新增两组32/120训练及两次完整排序评测，不新做直接生成、验证、HPO或种子；NELL暂缓。见`../08_experiments/Hard_Negative_Contrastive_GRIP/docs/fb_rerank_to_k_chain/`。

历史启动记录（当前结果见上）：2026-11-06 23:49启动FB三模型同候选重排：复用Full、Full配额匹配随机与Uniform固定权重，串行评估同10,000题和原十选项，无新训练、HPO或选模。前32题用于吞吐/显存记录并计入Full正式输出，不按分数方向改变顺序。预检保留12题非gold归一化同名干扰选项，不合并或删题；所有gold仍唯一。当前尚无新完整排序分数。安排见`EXPERIMENT_ROADMAP.md`，运行与审计见`../08_experiments/Hard_Negative_Contrastive_GRIP/docs/fb_matched_rerank/`。

2026-11-06新增完成CPU分层分析：用train关系频次确定边界215/689，完整纳入10,000题。Full相对Full配额匹配在低/中/高频分别净−17/+1/+23；低频EM60.92%/65.05%，未显示低频补偿性优势。按215个测试关系等权，Full75.21%、配额匹配76.15%。原始50,000个方法判定、20行micro/macro和16行配对切片独立复核；所有分组、负差与日志保留。已写入正文和附录，无新GPU训练。证据见`artifacts/fb_frequency_slices_seed2026/`。

## 2026-11-06 20:09完成：FB频率桶匹配随机对照

| 方法 | 正确数 / 10,000 | 直接解码EM |
|---|---:|---:|
| Random-9 | 8,648 | 86.48% |
| Frequency-matched Random-9 | 8,983 | 89.83% |
| Profile-only-9 | 8,489 | 84.89% |
| Violation-only-9 | 8,709 | 87.09% |
| Full SC-CL-9 | 8,990 | 89.90% |

Full−频率匹配随机为+0.07个百分点、净7题：Full独有正确348题、反向341题，共同正确8,642、共同错误669。频率匹配随机−均匀随机为+3.35个百分点、净335题（纠错534、退化199）。两种模型有689题判定不同，不能把总体EM接近写成逐题相同或统计等效。

**证据边界收窄**：当前单seed获选配置中，保持Full诱导的逐题训练频率桶配额后，在桶内随机选候选得到与Full接近的EM。不能再用Full相对均匀随机的+3.42pp直接证明联合选择超出频率分布的独有收益；频率替代解释未被排除。也不能断言频率造成全部收益或结构无效。桶配额来自Full候选库，携带Full采样信息，并非独立于Full的一般频率采样器；这是桶匹配，不是精确频次或B1困难度匹配。保留464条train-pair修复、测试历史、单seed和Full获选配置的限制。

本轮按预定32步/120步调度结束，固定第32步后仅一次10,000题测试，无新全量验证、HPO或重复种子。训练、评测与报告均完成，后台已退出。模型、四检查点/optimizer/scheduler/RNG、原始response、日志、冻结代码及逐候选诊断全部保留Linux。五行表、五方法逐题CSV、频率匹配诊断、训练历史与完成审计见`artifacts/fb_frequency_matched_control_seed2026/`。下一步据此收窄论文叙事，本轮不追加GPU训练。

## 2026-11-06 完成：FB固定配置组件消融

两组新实验均完成32步训练及各一次10,000题完整直接解码测试；四行表于北京时间11:56生成，守护正常退出，未继续其他训练。

| 候选来源 | 正确数 / 10,000 | 直接解码EM |
|---|---:|---:|
| Random-9 | 8,648 | 86.48% |
| Profile-only-9 | 8,489 | 84.89% |
| Violation-only-9 | 8,709 | 87.09% |
| Full SC-CL-9 | 8,990 | 89.90% |

Full−Violation为+2.81个百分点（净281题，纠错582、退化301）；Full−Profile为+5.01个百分点（净501题，纠错755、退化254）。Violation−Random为+0.61个百分点，Profile−Random为−1.59个百分点；结构画像单独使用的负结果必须保留。

结论限于seed2026及此前针对Full验证选定的固定配置：联合使用取得本表最高观测性能，结构项在保留B1违例反馈时有条件性增量；不能声称结构单独有效、普适协同、统计显著或跨种子稳定。全部方法共享464条train-pair QA修复及历史测试暴露条件。两组组件不做新全量验证、HPO或重复种子，实际32步并保持120步调度。

原始预测、四检查点/optimizer/scheduler/RNG、冻结代码、bank及日志均保留在Linux运行目录；借用输入所在的Random运行目录也必须保留。完成复核重算40,000条模型-题目正确标记、核对10,000行四方法配对表及424个归档文件SHA。论文CSV、LaTeX、结果及完成审计见 `11_paper/artifacts/fb_component_ablation_seed2026/`；两个单信号组另有独立产物目录。下一步转入结果写作，本轮停止训练。

2026-11-05 21:27（北京时间）新增完成：FB15K237-2 的单种子固定配置 Random-9
对照已完成32步训练、17,535题完整验证与10,000题完整测试，全部模型与过程文件保留。

| 同一配置下的候选来源 | 完整测试正确数 | 直接解码EM |
|---|---:|---:|
| 原SC-CL-9获选模型 | 8,990/10,000 | 89.90% |
| Random-9 + 相同InfoNCE | 8,648/10,000 | 86.48% |

SC-CL相对Random净增加342题（+3.42个百分点）：SC-CL正确而Random错误553题，
反向变化211题，共同正确8,437题，共同错误799题。Random完整验证为15,196/17,535，
EM=86.660964%。两臂复用同一Stage1、训练QA、train-known合法池、K=9与训练设置；
实际优化32步，保持120步调度长度。模型在新验证/测试前按预先固定的第32步冻结，
没有重复种子、重采bank或测试后续搜。证据及论文CSV/LaTeX见
`artifacts/fb_random9_control_seed2026/`。

该对照支持“在已有SC-CL获选配置及seed2026下，组合候选采样优于同池均匀随机”。
配置此前针对SC-CL验证表现选定，不是双方等预算调参后的最优性能比较；不能单独
归因于结构分量或排除关系频率解释，也不提供跨种子稳定性。已有464条train-pair修复
和历史测试暴露条件继续保留。NELL随机、单信号与频率匹配仍未完成；FB单信号及频率桶匹配现已完成，见本页最新记录。

2026-11-05核验：下述NELL两组局部搜索已于05:12（北京时间）完成。降低候选损失
权重的配置在完整验证中为4335/4950（87.575758%）；降低学习率的配置为4353/4950
（87.939394%）。均未达到既定完整验证目标约88.341414%，也未超过此前最高开发验证
4363/4950（88.141414%）。本轮记录no-go，没有测试新模型，未产生新测试分数。
证据见 `artifacts/nell23k_round2_no_go_20261105.json`；两份完整验证共9900条预测的
正确标记、提示/答案及权重身份已复核。原NELL完整测试87.800931%保留，预算未扩展。

2026-11-04后续授权：用户要求继续提高NELL分数，已另开两组Stage2局部搜索（降低候选
损失权重或学习率，各最多48步），从固定原Stage1开始，复用候选库与评测缓存。
完整验证须超过此前最高开发验证88.141414%至少0.2个百分点，才冻结并再测试一次。
启动时新轮尚无分数；本轮属于已有测试暴露后的开发探索；原三数据集完成结果与NELL续训负结果
继续独立保留。计划见 `../08_experiments/Hard_Negative_Contrastive_GRIP/docs/nell_round2_20261104/PLAN.md`。

本轮三数据集Stage2搜索及追加的NELL续训已全部结束，完整测试和模型归档复核通过。
以下保留各数据集原先按验证集冻结的搜索结果；追加NELL探索另列并保留负结果。

| 数据集 | 方法完整测试EM | 匹配B1完整测试EM | 原文参考 | 相对原文数值差（百分点） |
|---|---:|---:|---:|---:|
| NELL23K | 4340/4943，87.800931% | 4181/4943，84.584261% | 87.74% | +0.060931 |
| CoDEx-M | 9958/10311，96.576472% | 9727/10311，94.336146% | 94.42% | +2.156472 |
| FB15K237-2 | 8990/10000，89.900000% | 8187/10000，81.870000% | 88.75% | +1.150000 |

FB于2026-11-04 03:06（北京时间）完成并自动核验归档；同提示、候选顺序、目标和ID
均对齐，paired rescue=1169、regression=366，净增加803题（+8.03个百分点）。
获选trial1/step32在完整验证上的EM为89.905902%，测试前已冻结模型。
证据见 `artifacts/fb15k237_2_single_seed_test_20261104.json`。
控制与方法共同使用了此前记录的464条train-pair关系QA修复，不能隐去该输入条件。

追加NELL低学习率续训于2026-11-04 10:19结束并归档：总Stage2步骤64，完整验证
从4339/4950增至4363/4950（+24题），但完整测试从4340/4943降至4337/4943，
EM=87.740239%，少3题（-0.060692个百分点）。这次探索没有进一步提高测试分数，
作为负结果保留；原已冻结的87.800931%结果及其权重继续独立保存。
证据见 `artifacts/nell23k_refinement_test_20261104.json`。

三组结果均为seed2026、本地固定协议的单次观测；数值超过原文参考不能写成严格论文
复现、多种子统计或纯对比损失的隔离收益。完整汇总见
`artifacts/stage2_three_dataset_completion_20261104.json`。主队列、NELL续训与完成监控
均已正常退出，未根据测试结果追加搜索预算。

2026-10-30 执行范围补记：本轮按用户要求仅做 NELL/FB/CoDEx-M 的单 seed=2026
Stage-2 超参数搜索；复用并固定各自的 Stage-1 权重，多 seed 暂缓。
2026-10-30 时新队列尚未产生完整测试结果；以下旧行仍作为历史实验记录保留。

2026-11-02 新增：NELL 单 seed=2026 的当前 Stage2 搜索已完成一次完整测试。
验证选定 trial1/step32 后停止该数据集搜索，再评估固定模型；4,943题正确4,340题，
自由生成 EM=87.800931%。原论文v2表3的 GRIP-qwen-7b 参考为87.74%，
本地观测数值高0.060931个百分点。匹配同题、同候选提示的当前B1为4,181/4,943，
EM=84.584261%；净增加159题。它不是下方历史87.457%的另一份B1。
证据与只读模型归档在 `artifacts/nell23k_single_seed_test_20261102.json`。
归档权重位于Linux保留目录，通过硬链接保留，不额外复制2.2GB权重块。
这是单次本地协议观测；此前NELL测试已有探索性暴露、任务生成使用过验证few-shot，
且方法包含Stage2调参（包括与控制不同的Adam epsilon），不能写成纯损失项的隔离收益、
多种子结论或已完成全部论文协议对齐。该时点CoDEx与FB正式方法测试尚未完成。

2026-11-03 新增核验：CoDEx-M / seed2026 已完成10,311题完整测试，
trial1/step32自由生成正确9,958题，EM=96.576472%；原论文表3参考94.42%，
本地观测数值高2.156472个百分点。同问题、候选顺序和答案的匹配B1正确9,727题，
EM=94.336146%，方法净增231题（+2.240326个百分点）；paired rescue=301、
regression=70。20,622条预测正确标记已重算、问题ID与提示对齐已核验。
验证选定后冻结模型再测试，完整验证EM=96.469447%，当前搜索保持关闭。
证据见 `artifacts/codexm_single_seed_test_20261103.json`；获选权重以只读硬链接
保留在Linux论文归档目录，不增加权重数据块。当前Stage2采用5-epoch调度并选中第32步，
与论文CoDEx的10-epoch设置不同；任务生成与提示协议仍需审计，不能声称严格论文复现、
多种子结论或纯损失项隔离收益。2026-11-03时FB train-only bank及wiring已完成；Stage2第8步后
曾遇CUDA异常，随后恢复又被WSL路径别名误判阻断。路径判断已修复，正从完整第8步
检查点恢复；该时点FB尚无本轮完整方法测试结果，NELL新续训等待该队列结束。

## 当前结论

当前论文是“单种子实测 + 未完成实验协议”的中期稿，不再把所有数字视为 preset。

### 已完成且可用于正文的证据

1. **NELL23K / SC-CL-9 / seed=2026**
   - 训练 run：`08_experiments/Hard_Negative_Contrastive_GRIP/results/runs/nell23k_structure_counterfactual_3090_20261021_06_train`
   - Stage 2：10 epochs、240 steps、12,148,720 input tokens；训练完成，adapter、预测和 summary 齐全。
   - train-only bank：3,253 行，每行 K=9，`rows_failed=0`；wiring 报告 `train_only=true`、`same_questions_as_task=true`、manifest hash 已记录。
   - 自由生成：4,943 条测试 QA，EM=87.032%（`listed/predictions_correct.jsonl`）。
   - 官方候选 teacher-forced 重排：4,943 条，EM/H@1=91.523%、MRR=95.270%、H@3=99.069%、H@10=100%。相对同一模型自由生成的 EM 差异为 +4.491 个百分点；这不是自由生成提升。
   - B1 与 SC-CL 的同候选列表配对重排目前仅有前 200 条：B1 EM/MRR=88.50%/93.36%，SC-CL EM/MRR=91.00%/94.96%；配对 rescue=9、regression=4、both-correct=173、both-wrong=14。

2. **NELL23K / B1**
   - 原始 B1 自由生成覆盖 4,943 条，EM=87.457%，可作为生成锚点。
   - B1 的同候选列表闭集 full 结果尚未完成，因此不能把 SC-CL full MRR 与 B1 full MRR 直接排名。

3. **FB15K237-2 / 历史候选 InfoNCE-i0**
   - 本地 processed test 与历史产物 hash 相同：`c77dde51aafc7b1ce3a5011ade914343c2689f8b38b12774ea4840ec1c9068ed`。
   - B1 candidate score：10,000 条，EM/H@1=79.91%、MRR=88.007%、H@3=95.80%、H@10=100%。自由生成 EM=73.23%。
   - i0 candidate score：10,000 条，EM/H@1=91.62%、MRR=95.412%、H@3=99.20%、H@10=100%。自由生成 EM=88.69%。
   - i0 来源为历史 `fb15k237_i0_paired_candidates.json`，LoRA rank=24、Stage 2 epochs=5、lambda=0.1 等均与当前 SC-CL 契约不同；该结果只作为历史候选 InfoNCE 辅助证据，不是 SC-CL 的 FB 主结果。

4. **WN18RR / SC-CL 单种子探索性直接解码**
   - train-only bank：2,709 条关系问答，每条 K=9，`rows_failed=0`；wiring 记录 `train_only=true` 且与任务问题对齐。
   - 在完整 valid 的 3,034 条问题上选定 `lambda_candidate=0.25`，随后完成一次 3,134 条全测试的直接解码评估，EM=86.886%。训练达到 5 epochs / 125 steps。
   - 同一测试文件上的本地 B1 直接解码 EM=32.674%；与原论文 WN18RR 的五次运行均值 64.30% 有较大差距，复现口径尚需解释。当前没有该获选模型的完整候选重排、匹配随机对照与多种子，故只作附录探索性记录，不进入主效果或跨图收益结论。

## 尚未完成、不能写成实测结论

- NELL 的frequency-matched Random-9，以及NELL/FB的ErrorMemory-9（FB频率桶匹配已完成）；
- NELL 的Random-9、Profile-only、Violation-only（FB固定配置Random与两个单信号组已完成）；
- 五个训练种子 2026--2030 的均值、标准差、bootstrap CI 和显著性；
- NELL 的 K/rho/tau 敏感性、假阴性 held-out overlap、切片和完整资源剖析；
- WN18RR 获选模型的完整候选重排、匹配控制、多种子与本地 B1 复现解释；CoDEx-M 的Random-9等消融、多种子和论文协议对齐；canonical FB15K-237、YAGO3-10 和 CoDEx-S/L 暂缓。

### CoDEx-M 数据资产及状态沿革

- 官方 CoDEx-M commit `3132e426c2a6b643b70bad679905a3a6270be440` 已固定，17,050 entities、51 relations、185,584/10,310/10,311 train/valid/test 正例完整转换；valid/test 关系 QA 均为全量。
- 10 选 1 候选由 train 关系标签确定性构造，过滤相同实体对的 train-known 关系；CoDEx 官方 tail-corruption 硬负例单独保留，不作为关系候选真值。
- 当前冻结候选审计：train-known 冲突为 0；val 92,790 个负候选中有 8 个与持出正例重叠、92,782 个开放世界未判定；test 92,799 个负候选中有 6 个持出正例重叠、92,793 个未判定。未判定不计为假例。
- 上述为早期只完成数据转换时的记录；后续已完成任务构造、Stage1/B1恢复、SC-CL候选库与Stage2搜索，2026-11-03核验完整方法测试，见本页新增记录；不再标记为 `pending_inference`。

## CLEGR：排除在当前论文范围之外

- 本文研究对象是固定实体对上的关系候选排序；现有 SC-CL 的关系画像、B1 违例分数、关系词表候选库和 MRR/Hits 均针对这一任务定义。
- CLEGR-Facts/Reasoning 是图级问答，包含路径、拓扑、聚合等问题和异质答案空间。把关系候选 SC-CL 直接迁移过去会改变反事实定义、候选空间和评估目标，因此 CLEGR 不进入当前论文的实验矩阵、主表或跨数据集结论。
- 用户报告的异机 CLEGR 运行相对原论文高 `0.415`，作为内部旁支信息保留；当前工作区没有该运行的原始产物，且此结果不用于当前论文的正面或负面结论。现有本地低预算评估（6,460 条、EM=27.15%）也不属于 SC-CL 证据。
- 若未来另立 CLEGR 研究，应单独定义并实现图编辑反事实与确定性答案验算，遵循 GRIP 的 CLEGR 协议；本地 `paper_protocol.py` 将 `clegr_reasoning` 的主指标设为 `llm_as_judge`，judge 为 Qwen2.5-32B-Instruct，测试数为 400。该协议不纳入本文。

## 正式替换规则

只有当每个方法、数据集和 seed 同时具有原始 prediction、闭集 score、自由生成输出、
配置、数据/adapter hash、日志和 question-ID 对齐报告时，才可从“待运行”改为“observed”。
历史 i0 不得被重命名为 SC-CL；候选重排 EM/MRR 不得写成自由生成性能提升。

2026-11-07存储门限更新：Ubuntu VHDX在C盘，宿主C盘仅余约5.6GiB；当前K3、待运行K15及NELL/WN四个控制的training目录已保留原件后按SHA核验重定向E盘，逻辑路径/训练配置不变、K3进程未重启。新守护按E盘真实余量、每图保留需求及8GiB预留核验后才接续，不把Linux虚拟余量当作宿主空间。K3已保存完整第8步并继续；新来源对照仍无性能。

2026-11-08写作同步：已完成的FB三来源匹配重排与K3/9/15敏感性正式进入主文（tab:fb-rerank、tab:fb-k-sensitivity）；新增analysis章节承担频率分层与K边界解释。C2保持收窄，C7仅为单seed固定配置下的有限范围排序敏感性；NELL/WN运行中对照不纳入新性能结论。当前唯一全文入口main/main.tex与main/main.pdf。
