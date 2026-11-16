# Llama 四数据集主表与监控计划

2026-11-11；用户已明确授权存储清理，80份文件按清单删除，释放49.385GiB；108份保留文件大小/mtime一致，见storage_reclaim_receipt.json。Llama四个分片及配套文件全部通过SHA，四图聊天转换及8次CPU预检已完成，43项相关回归通过；WN Stage1已启动，尚无Llama模型性能。后续状态看运行根status.json。

## 固定目标

使用GRIP原文Llama3.1-8B及仓库映射`llama3-8b = meta-llama/Llama-3.1-8B-Instruct`，在WN18RR、FB15K237-2、CoDEx-M、NELL23K上生成B1与SC-CL配对主表。原Qwen结果独立保留。使用guardenv正式Python，seed2026；不自动扩展种子或HPO。

每图重新训练Llama Stage1及generation-only B1，并从同Stage1分叉SC-CL；不能使用Qwen adapter。冻结Llama B1后重新评分train关系，构造SC-CL候选bank，不能将Qwen teacher评分视为Llama teacher。验证选模及训练预算必须在正式测试前钉住。具体步数及两臂优化设置需在输入盘点后写入可执行契约，未冻结前不启动昂贵计算。

## 模板与数据

复用已有任务的语义内容；现有QA包含Qwen的im_start/im_end标记，需解析消息并用Llama原生chat template重新编码。对全部QA核对消息角色、内容、答案、question ID和顺序，更新派生任务SHA及绑定的eligibility身份。训练context原始文本保持同一语义内容。

评测保持现有原题、原选项、原顺序及EM规则，WN为11选项，其他为10。保留完整直接EM及同原候选列表MRR/H@1/H@3。四图验证集与测试集身份需逐项固定。WN既有55条未核实训练实体对及B1复现问题必须显式审计，不能静默声称清洗完成。

## 存储准入

实际C盘仅余约3.9GB，E盘仅余约6.3GB；WSL虚拟根目录报告761GB不代表宿主物理空间。Llama不在本地。

已从ModelScope仓库API获取文件清单：所需4份safetensors共16,060,556,376 bytes，约14.96GiB；另有tokenizer小文件。仅下载HF格式分片；排除`original/consolidated.00.pth`，避免再下载一份16GB原始权重。

`storage_reclaim_proposal.json`仅为提案：20个早期检查点的80份tensor/optimizer/scheduler/RNG文件，共49.385GiB；保留6组实验全部最终adapter及最后恢复点、全部JSON/配置/日志、曲线、bank、原始预测和候选分数。删除后早期模型/恢复状态不可找回。此前保留全部检查点的约定仍有效，本提案已由用户明确允许并按原清单执行，回执独立保留；不得扩大清理范围。

新运行共享一份底座和输入文本；每个活动阶段保留一个完整恢复点，阶段完成且最终adapter及日志身份核验后，仅新运行标记为临时的中间tensor可按冻结保留策略清理。最终Stage1/B1/SC-CL adapter各一份，不重复复制到论文目录。保留原始预测/候选分数及其压缩归档、bank、配置、代码快照、SHA、训练曲线和资源日志；论文目录保存小体积结果/配对CSV及证据索引。最终实际空间预算必须按Llama adapter大小核定后写入契约。

## 运行和监控门

单卡RTX3090 24GiB，串行。每个任务启动前核查真实C/E余量、无其他GPU计算作业、上游输出完成及输入SHA。先做Llama tokenizer/数据入口与显存预检，再部署持久队列。

监控每30秒采集进程、GPU显存/利用率、C/E真实余量、日志mtime/最近进度和退出码；区分模型加载、tokenization、训练、检查点保存及评测，不能仅凭GPU利用率低判死。worker失败、身份变化、产物缺失、磁盘不足或非有限损失阻断下一阶段，记录现场；不自动改预算、重采bank、换模型、清理旧实验或无限重试。WSL重启后须重新核对状态，不能保证守护跨实例存活。

目前尚无运行worker，因此没有Llama性能或训练进度。下一步为确认存储方案，再完成小文件tokenizer检查、可执行契约与队列；所有训练/评测结论只来自完整实测产物。

## 执行配置补记

B1与SC-CL使用各图原Qwen获选Stage2配置固定迁移：WN125步/125步调度，FB/CoDEx32/120，NELL32/240。每图Llama Stage1训练1 epoch。无新HPO或测试后改预算；微批1，累积步数保留原有效批大小。两臂均启用梯度检查点，训练后统一做两种完整测试评测。具体源配置、数据哈希、实际argv和代码清单见campaign_contract.json。

## 2026-11-11 03:06实际启动

底座四个分片和小文件全部通过SHA256。48,784条QA原生聊天内容核对、四图8次CPU入口检查、28,388题选项/gold核对完成；WN保持55个未核实实体对限制。发现并修复Llama聊天文本重复BOS，训练与评测均验证单BOS，相关回归43项通过。修复发生在GPU训练前，旧代码及CLI预检记录另存prelaunch历史，不冒充从旧训练恢复。

主tmux会话llama_four_20261111、独立看门llama_watch_20261111；运行根/home/kieran/grip-cu-runs/llama_four_20261111。03:06 WN Stage1已开始加载正确Llama底座到GPU；并非四图实验完成。当前状态、日志和告警以status.json、watchdog.json、alerts.jsonl为准；论文小产物入口11_paper/artifacts/llama_four_seed2026/。

## 首次启动失败及native PAD修复

首次WN Stage1在任何优化步之前，因默认新增[PAD]导致embedding扩容临时显存不足，宿主C盘同时触及保护线；控制器停止且未接续。失败状态、stderr、控制器日志均保存于运行根recovery/native_padding_attempt1/，不视为成功训练或断点续训。

修正为复用Llama原生finetune_right_pad_id（128004），词表保持128256，不增加embedding行。CPU tokenizer检查通过，修正代码重新冻结并记录padding_recovery.json后，按相同预算从头重新启动首图。此变更仅处理padding，未量化模型、缩减训练预算或更换底座。既有带[PAD]的adapter以及Qwen的padding行为保持兼容。

独立看门程序正在运行，当前异常以watchdog.json为准；alerts.jsonl中的首轮失败仍保留，不将恢复后的正常状态解释为之前没有失败。

03:15恢复后真实GPU验证：LlamaForCausalLM在cuda:0、42,467,328个LoRA可训练参数、Stage1已进入0/320训练循环；未触发embedding扩容。此时未报告任何完整训练/测试性能。

## 2026-11-11 C盘运行期空间修复

首图实际完成2/320步（loss3.096/2.264）后，C盘降至约380MiB，控制器按保护线停止；未产生检查点，不能恢复这两步。状态与完整日志保存在运行根recovery/c_disk_after_step2，额外执行开销须计入历史。

宿主Windows分页文件位于C盘，分配约39GB，训练退出后C盘余量回升；E盘仍有充足空间。将三份现有Stage1 adapter的大权重从C复制到E、核对SHA后原子替换为原路径符号链接，模型内容全部保留，迁移回执为c_to_e_model_relocation.json。C盘可用约9.7GiB，E盘约33.7GiB。

新队列每阶段启动要求C盘至少6GiB，运行中低于1GiB停止；每优化步保存且仅保留一个恢复点。只改变恢复频率，不改变320/125/32等实际训练预算、调度、采样或模型精度。修正后同预算从头启动，不能称从step2续训。

## 9.7GiB仍不足的再次恢复记录

本次09:55检查发现前次队列在2/320后已保护停止。首次迁移3份模型后C空闲约9.7GiB，但重新加载30秒后瞬时降至692,277,248 bytes，再次触发保护，未完成新优化步。因此不能把49abf2记录的重新启动解释为已持续运行成功。

进一步迁移同项目10份大权重，并按SHA去重保留内容，所有原路径继续访问。此操作不丢弃任何模型；回执为c_to_e_deduplicated_relocation.json。单次恢复监督器等待全部文件验证完成、C空闲超过24GiB且E超过12GiB后才冻结新配置并启动，不做循环训练重试；具体状态看运行根storage_recovery_wait.json。后续队列C启动余量改为20GiB、运行保护1GiB，每步保存且保留最近一个恢复点，训练与评测预算不变。

已确认模型加载与训练期间C空闲剧烈变化；Windows分页文件约39GB是系统占用背景，但尚无文件级跟踪证明全部瞬时变化均来自分页文件。

## 2026-11-15 FB Stage1降速恢复

WN18RR已完成两臂训练与完整评测，结果在论文产物目录；FB Stage1在336至338步出现异常长的单步时间。停止前核验checkpoint-338的adapter、optimizer、scheduler、RNG与trainer_state并记录SHA；旧日志与契约存档于运行根recovery/fb_s1_slow_step338。仅重启本队列进程，由原入口自动恢复338/578，不修改训练代码、精度、输入、调度或总预算；未提交的梯度计算放弃，额外开销保留。新旧训练argv逐项一致。

恢复后已完整保存checkpoint-339，第一新步245.9433秒、loss0.57583；这证明恢复链路可用和首步耗时改善，尚不证明长时间稳定。显存压力仅为待验证解释，不能据此排除宿主暂停等影响。新增训练日志超过30分钟无更新告警，GPU利用率不作为唯一进度依据。详细证据见fb_step338_recovery.json及fb_step338_resume_validation.json。四图实验尚未完成。

后续验证：checkpoint-340已完整保存；恢复后第二步242.8001秒、loss0.64873。连续两步约4分钟，尚不据此承诺剩余总耗时。

## 持续监控与排期（2026-11-15T01:04:03.956727+08:00）

用户要求持续监控直到任务结束。新增独立tmux会话llama_completion_20261111，每60秒只读核对控制器、训练检查点、真实步速和空间；每15分钟或状态变化记录一次历史，不占GPU、不修改冻结训练契约、不自动重试。遇到失败保留现场与告警并持续观察，需外部处理；当前接口没有对话唤醒能力，不承诺助手离线期间自动介入故障。

运行根completion_monitor.json为最新监控，eta.json为滚动排期，completion_monitor_history.jsonl为低频历史。结束后核对12个阶段标记、两臂完整测试样本数、预测行数、adapter SHA、教师评分检查、8行主表与原始汇总一致性；通过后生成completion_audit.json并退出。WN真实产物审计通过，临时副本EM被篡改的反例被拒绝，死控制器与30分钟停滞反例均触发告警。验证及运行命令见completion_monitor_validation.json/launch.json。

排期由WN实测耗时、冻结步数与训练关系候选数量外推，不是置信区间。当前FB剩余约48小时、CoDEx-M约56小时、NELL23K约36小时；合计约139小时（5.8天），按0.8至1.5倍排期约5至9天。预计中心时间2026-11-20晚（北京时间），范围约11月19日至23/24日。估算假设宿主与WSL连续运行，不能包含尚未知的停机时间。完整来源与假设见eta_workload.json。四图全部完成一项仍未勾选。

## 2026-11-16 FB持续降速与显存缓存维护

FB已完成421/578步。上一轮恢复后339至377步常见约210至245秒/步，378步起再次明显降速，最近五步约880至1380秒/步，GPU接近24GiB。独立监控已如实记录告警；原因尚未唯一确认，不能声称作业持续正常。

停止前校验421恢复点的六份关键文件SHA，并保存原日志、Trainer状态、契约与监控现场至运行根recovery/fb_s1_cache_step421。新增显式GRIP_CUDA_CACHE_MAINTENANCE=1开关，在优化步结束后释放未使用CUDA缓存并记录allocated/reserved/free；不在梯度累积的每个微批清理。仅本Llama队列启用，默认关闭。FB从421步恢复，后续S1/B1/SC-CL均启用；已完成WN保持原结果，运行维护差异需披露。

四步bf16 CUDA小模型（AdamW及dropout）验证开启/关闭维护时loss、参数、optimizer及CPU/CUDA RNG逐位一致，默认关闭与显式启用检查通过。这不是全Llama等价性或提速证明。新旧训练argv和数据契约逐项一致，代码与运行维护开关变更留痕重新冻结；不更改采样、精度、学习率或总预算。真实恢复的新检查点与显存日志尚待核验后更新验证文件。

02:12实测验证：已完整保存checkpoint-422（422/578），恢复后的第一步222.2686秒，loss0.58580。回调记录allocated前后均16,594,372,608 bytes，reserved由19,746,783,232降至16,622,026,752 bytes，释放3,124,756,480 bytes（约2.91GiB）空闲缓存。证明回调实际释放空闲缓存和首步耗时改善，不证明整个后续训练已持续稳定，也不将显存压力认定为唯一原因。

## 2026-11-16 B1后启动余量恢复计划

FB Stage1已完成578步，B1已完成32/120调度步，并保存最终adapter。13:05接续score前C盘检查未满足20GiB门槛，故队列安全停止，score尚无worker或部分日志。15:34余量已回升约29GiB。修复范围仅控制器：保留20/4GiB启动门与1GiB运行保护，改为每30秒观察、最多等待20分钟后仍不足才停止；不改训练/评分argv、模型、数据或预算。等待状态必须持续写心跳，ETA不得将等待扣作已执行计算。

接续前还将保留清理历史，并修复完成阶段重复读取时覆盖清理回执的问题；最终adapter哈希验证后，仅清理本轮已完成阶段的临时checkpoint tensor（包括PEFT嵌套路径），不删除最终模型。验证包括空间回升、等待超时、完成阶段跳过、保留回执幂等与adapter身份不一致拒绝；确认score真实进入计算后才记录本阶段完成。失败现场与原清理回执保存在运行根recovery/post_b1_launch_reserve。

15:44接续验证：FB score已真实输出完整QA评分块；教师adapter身份与已保留B1完全一致。目标3109题，每题233个去重后的关系标签（raw关系ID为237，估算应使用实际标签词表而非原始ID数）。首题完整233行评分及QA汇总已落盘；Stage1/B1标记未变、未重跑。已核对旧Trainer状态一致后从归档补回WN的11条历史清理回执；本轮只清理已完成WN/FB Stage1遗留的嵌套临时权重，共339,789,472 bytes，最终模型均保留。
