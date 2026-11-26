# Section plan：SC-CL

更新日期：2026-11-26。仅修订论文展示；方法和实测记录不变。当前为单种子中期稿，不代表投稿就绪。

| 章节 | 论证职责 | 当前证据与展示 |
|---|---|---|
| Abstract / Introduction | 提出关系判别扩展，区分系统结果与机制归因 | 三主图直接EM；FB Full/Uniform/单信号及独立频次规则；保留频率未排除限制 |
| Method | 如实定义画像、B1违例、混合采样与固定bank | 公式、参数、伪代码不变，仅更新后续实验指向句 |
| Experiments: configurations | 展示验证选定配置相对本地B1 | tab:latest-direct不变；不隔离调参与候选目标贡献 |
| Experiments: controls | 比较固定Full配置下的来源 | tab:fb-controls五行；保留Profile低于Uniform负结果 |
| Experiments: ranking | 区分生成和原选项内排序 | tab:fb-rerank为Full、Uniform、独立频次比例三行 |
| Experiments: cross-dataset | 比较NELL/WN的Full--Uniform | tab:cross-dataset-sources四行；WN仅历史候选池探索性 |
| Appendix: cross-source pairs | 保留Full--Uniform逐题变化 | 两行；WN55实体对/B1差异、NELL早期检查点缺失 |
| Analysis: transitions | 同时报纠错、退化及净差 | Full对Uniform/单信号/独立频次、Uniform对独立频次 |
| Analysis: frequency slices | 检查目标频次层级 | Full与Uniform低/中/高频净10/85/247；不外推长尾或因果收益 |
| Analysis: sampling | 描述冻结库实际选择行为 | 原CSV导出独立paper_20261126图版，区分解析与实测Uniform |
| Analysis: K | 检验更多负例是否单调改善排序 | K3/9/15不变，同十测试选项、非等FLOPs |
| Discussion / Conclusion | 依据剩余证据界定结论 | 指数1频次规则不代表其他频率解释；独立结构因果收益与跨种子稳定性未建立 |
| Appendix: reproducibility | 区分历史与当前参数 | 主设置不变；宏平均保留四方法，不伪造独立频次分层 |
| Appendix: historical | 保留旧NELL模型与成本 | 历史身份、前200题范围、旧版负结果不改 |

论文展示排除Full诱导逐题频率桶配额Random-9的正文/附录结果、曲线、协议和解释。该实验仍为已完成实测，原结果、日志与审计不删除；矩阵只追加展示状态。原图及旧稿PDF保留内部，不是当前论文输入。

叙事顺序：关系判别扩展与可审计候选 → 当前配置结果 → 来源与独立频次控制 → Full--Uniform跨图与分层 → K与采样诊断 → 单种子和归因限制。

仍缺：CoDEx-M主模型完整重排与Uniform控制、严格优化配置对齐的generation-only控制、等预算选模、多种子、WN核验/B1复现解释和持出正例重叠审计。本次不启动这些实验；复用结果不计作重复训练。
