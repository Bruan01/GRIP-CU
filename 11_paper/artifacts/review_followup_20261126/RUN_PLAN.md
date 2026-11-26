# 首批补实验执行计划

启动：2026-11-26夜间；本地记录日期2026-11-27。第一阶段在单张RTX3090 24GiB上串行执行，使用guardenv，现有模型及所有旧产物只读复用。

## 已完成CPU工作

强配额对照恢复、逐题配对统计、Llama–FB已有评分核对、训练参数预检、Llama B1优化字段核对、候选正例重叠审计。完成记录在根目录`实验补充11.27/`。稿件须在重新编译并检查后才记为完成。

## 已冻结的GPU队列

| 顺序 | 任务 | 类型 |
|---|---|---|
|1|llama_nell_b1_test|test|
|2|llama_nell_b1_rank|rank|
|3|qwen_fb_generation_only_train|train|
|4|qwen_fb_generation_only_test|test|
|5|qwen_fb_generation_only_rank|rank|
|6|qwen_codex_full_rank|rank|
|7|qwen_fb_profile_rank|rank|
|8|qwen_fb_violation_rank|rank|
|9|llama_fb15k237_2_b1_test|test|
|10|llama_fb15k237_2_b1_rank|rank|
|11|llama_codexm_b1_test|test|
|12|llama_codexm_b1_rank|rank|

## 时间估计

基于既有实测：Llama三图B1直接/排名约12小时；Qwen已有CoDEx与两个单信号排名约5–7小时；新增FB32步generation-only及双评价约5–8小时；加加载/核验余量，首批总计24–36小时。该估计不是全部长清单的工期。
后续CoDEx来源训练、等计算量、独立HPO、条件匹配、重复种子、全词表/提示泛化及新数据确认分阶段设计；不将未排队项冒充已执行。完整规模可能进入周级，需按首批证据与预算进一步收敛。

## 存储与异常策略

复用E盘模型缓存和原adapter；新训练仅一个配置、最多一个checkpoint，训练目录位于E盘，新评测和日志位于Linux运行盘。Linux虚拟盘容量充裕不等于物理C盘无限；同时监测C和E。C低于15GiB或E低于3GiB时停止自己的worker并保留现场，不删除旧实验。
失败即停止队列并保留日志，不能跳过后继续汇总成完整结果；所有新模型与预测有独立命名，不覆盖旧主结果。不重选Full，不新增HPO，不依据新测试表现追加预算。

## 完成记录机制

独立记录器每15秒检查经验证后发布的completed_slices；每完成一个训练或评测阶段就在`实验补充11.27/`写一份MD，含结果、验证、耗时、来源、限制。运行/排队阶段不会记为完成。
