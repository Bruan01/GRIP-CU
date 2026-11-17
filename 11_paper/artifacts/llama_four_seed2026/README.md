# Llama四图：SC-CL与GRIP论文参照

2026-11-17按用户要求调整：只训练、评测本方法，并与GRIP论文对应数据集的Llama结果比较。后续不运行B1的独立测试或重排。仓库中方法名称仍为SC-CL。

每图流水线为Stage1 → 冻结B1教师训练 → train全关系评分 → 固定候选库 → SC-CL训练 → SC-CL完整直接生成与原候选重排。B1是SC-CL构建候选库的内部依赖，保留教师不表示独立基线复现。不能用论文中的一个分数替代教师模型。训练数据、模型、精度、既定步数及超参均未改变。

文献参照为[GRIP arXiv v2](https://arxiv.org/html/2511.07457v2)表2/3的GRIP-llama-8b：WN18RR 63.26%、FB15K237 77.79%、CoDEx-M 91.58%、NELL23K 77.40%。KG指标为答案精确匹配准确率。版本、核对日期及来源在published_llama_reference.json。原文WN为5次运行均值，本地为单种子。

各图新结果为`<dataset>/sccl_result.json`及metrics_sccl.csv；主表main_table.csv/tex区分paper_reported和local_measured。仅本方法实测提供H@1/MRR/H@3，文献未报告对应值，留空。未完成本方法的数据集不填推测值。WN已有的result.json、metrics.csv、paired_direct.csv及本地B1结果作为历史补充保留，新主表不会将它们替换为文献数值或重复评测。

文献分数与本地结果属于跨实现参照，不是同设置配对对照，不能据此计算配对显著性或将数值差全归因于方法。保留本地FB15K237-2任务、WN历史11选项及55个未核验训练实体对、单种子和Qwen获选配置固定迁移等边界。本轮无新HPO或测试后预算扩展。

仅WN的SC-CL训练和完整评测已完成。FB评分从已完成2343题的完整QA块接续；CoDEx-M和NELL23K随后串行执行。四图全部完成并核验后才产生有效的completion.json与completion_audit.json。

使用单份meta-llama/Llama-3.1-8B-Instruct底座；各图最终Stage1/教师/SC-CL adapter、原始预测、train分数、bank、配置、代码和SHA保留在运行存储，不重复复制大权重到论文目录。完成阶段只清理已核对最终模型身份的本轮临时检查点，并保留训练历史及清理回执。详见计划目录PLAN.md。

运行根为`/home/kieran/grip-cu-runs/llama_four_20261111`。status.json、completion_monitor.json、eta.json和alerts.jsonl记录进度、告警与滚动排期。独立监控每分钟观察，每15分钟或状态变化保存历史，直到四图SC-CL和文献主表完成核验；它不自动重试，也不能唤醒离线助手。C/E启动门为20/4GiB，最多等待20分钟回升，运行保护1GiB。GPU训练在每优化步后释放空闲缓存并保留显存日志。WSL及宿主须持续运行。

用户2026-11-17授权条件式超参搜索：先完成四图固定配置，未超过文献EM的图才进入验证集选择的有界搜索。最多4组LR/lambda组合、184优化步/图，完整验证集至少+0.2个百分点才做选中模型的一次测试；已见原测试结果的自适应开发标记保留。备用控制器在llama_validation_followup_20261117待机，当前未启动GPU搜索。搜索外存上限6GiB，共享底座/S1/教师/bank，保护原始结果；后续产物另存adaptive_hpo，不覆盖本表。策略、就绪检查及启动记录见计划目录validation_hpo_*.json。
