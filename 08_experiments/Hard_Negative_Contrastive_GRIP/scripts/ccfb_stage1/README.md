# Stage 1 评测与复核方法

**2026-12-14 已完成。** 复核[正式结果](../../results/archive/ccfb_stage1_seed2026/README.md)只需在实验目录执行 `python3 -B scripts/ccfb_stage1/verify_archive.py --final`。下方服务器命令用于重现评测流程。

[统计表](../../results/archive/ccfb_stage1_seed2026/REPORT.md) · [逐模型 CSV](../../results/archive/ccfb_stage1_seed2026/models.csv) · [配对统计 CSV](../../results/archive/ccfb_stage1_seed2026/paired.csv) · [逐关系与转移计数](../../results/archive/ccfb_stage1_seed2026/results.json)

本次只复用已训练的最终 LoRA 和已冻结的 Greedy 预测。清单基于[12 月 13 日原计划](https://github.com/Bruan01/GRIP-CU/blob/0626e0c7d1696bbdc63d62c85cebdfcc90b438aa/08_experiments/Hard_Negative_Contrastive_GRIP/PAPER_STORY_AND_REVISION_PLAN.md)。训练种子为 2026，未用测试集重新选择权重。所有命令均从 `08_experiments/Hard_Negative_Contrastive_GRIP` 执行。

## 如何读表

- `results.json` 的 `mode` 区分初始复算 `baseline`、过程中已完成的模型 `available` 与通过全部检查的 `evidence`。只有 `evidence` 代表 8 组主比较及 2 个额外对照已全部齐备。CSV 的准确率、区间、差值使用 0–1 比例，Markdown 的准确率为百分数，差值为百分点。表中差值直接用未四舍五入的数值相减。
- 正式结果按问题 ID 对齐。FB15k-237 有 10,000 题，WN18RR 有 3,134 题，CoDEx-M 有 10,311 题。WN18RR 每题有 11 个候选，其余为 10 个。NELL23K 只用 `.aligned.json`，推理保留 4,944 题，正式比较剔除 `nell23k:test:4943`。两套统计共用同一组逐题预测。
- Greedy 用官方标签抽取和归一化精确匹配。Relation-Macro EM 对测试集中有样本的每个原始关系分别算 EM，再作算术平均。FB15k-237、WN18RR 和 CoDEx-M 按 `source_relation_id` 分组。NELL23K 的金标本身就是关系 ID，另用原始三元组逐条比对。各关系的题数与正确数保存在 `by_relation`。
- OOV 指官方判错且归一化输出不在该题候选中。先识别空抽取，再区分词表内其他规范关系与未映射文本。FB15k-237、WN18RR 和 CoDEx-M 的词表取各自的 `rel2text.json`，NELL23K 取训练三元组的关系集合。多答案和宽松解析仅用于交叉诊断。回收率的分母为该模型的 Greedy OOV 数，分母为零时 JSON 用 `null`。
- 闭集使用原 `score_candidates`。对每个候选续写的词元对数概率求均值，不计前缀、填充、结束标签或 EOS。同分优先题面中靠前的候选。主结果 `candidate_top1` 以官方归一化判分。附加的 `exact_label_rank` 对原始金标字符串按题面顺序处理并列。`legacy_worst_tie` 仅用于复核旧摘要的保守排名。Llama / FB15k-237 B1 的主结果为 49.43%，原脚本保守 Hits@1 为 49.40%。该数据集有 14 题的不同候选在归一化后重名。
- `comparisons` 按从左到右的方向给出增益、回退、差值和三态转移，`greedy_to_closed` 在同一权重内比较解码方式。沿用原程序，对每题正确性差值 −1、0、1 的计数进行配对多项式 bootstrap，10,000 次，种子 2026，取 2.5% 与 97.5% 分位数。双侧精确 McNemar 检验仅使用不一致题，保留 log10(p) 以处理浮点下溢。推断限于题目级 Micro，未校正多重比较。Macro 差值为描述性结果。

## 路径勘误与来源

[inputs.json](inputs.json) 固定数据集、18 个权重文件、Greedy 预测、原脚本的 SHA-256 和正式计数。[sources.json](sources.json) 固定词表、两份复用的闭集预测及五份历史摘要的校验值。原始历史摘要中的本机项目绝对路径在入库时改为项目相对路径，数值未改动。原始问题、逐题预测与权重保留在计算服务器。

Qwen / NELL23K B1 需与主表的 Greedy 权重配对。以下路径相对 `results/runs/`。

| 来源 | adapter | 权重 SHA-256 前缀 | 正式 Greedy EM |
|---|---|---|---|
| 主表复现包与 CCFB 测试记录 | `ccfb/nell23k/seed2026/b1/b1/adapter` | `22a6d88cf707` | 4,339 / 4,943（87.78%） |
| 12 月 13 日原计划中的旧教师 | `paper_v2_nell23k/b1_seed2026/b1/adapter` | `982ed8a3fb1e` | 84.60% |

使用第一行的权重。Soft-Mix 使用 `paper_v2_nell23k/hpo_budget60_seed2026/trial_001/listed/adapter` 和同次选择的 `selected_test` 预测。Llama / FB15k-237 复用主测 10,000 题的两份原始打分，单独归档的 10,458 题确认集不进入主表。Qwen / FB15k-237 另比较 Soft-Mix、Top-9 Hard 与 teacher_shuffled。

## 无需服务器的复核

以下命令仅需 Python 3.9+ 标准库。第一条从归档的关系计数重算均值，按整数二项式求和复核双侧 p 值，并重建表格逐字节比较。第二条额外要求完整覆盖。

```bash
python3 -B scripts/ccfb_stage1/verify_archive.py
python3 -B scripts/ccfb_stage1/verify_archive.py --final
```

## 在原服务器复算

服务器需要现有 `results/runs/`、数据、离线模型及指定的 grip-exp 环境。`reference/` 只保存两个原文件的逐字节副本。实际执行时从原目录导入已校验的 `compare_candidate_scores.py`。不要直接从副本目录调用旧 shell 脚本，其相对路径依赖原位置。

```bash
grip=../RecurrentGRIP/v1_1_nell23k_first_2026-08-29/grip-exp
py="$grip/.venv/bin/python"
code=scripts/ccfb_stage1
run=results/runs/ccfb_stage1_closed_set_seed2026
"$py" -B "$code/analyze.py" --baseline
"$py" -B "$code/analyze.py" --available
```

本次部署将 `code` 设为 `$run/code`，独立保存在新增运行目录内，不覆盖服务器工作树中的脚本。启动或中断后续跑仅需以下队列入口。已有会话运行时无需再次启动。

```bash
"$py" -B -u "$code/run.py"
```

队列持有共享 GPU 文件锁，使用原 Llama 的 `test` 入口和 Qwen 的 `eval_listed_decode.py`，只传入 `--decode closed_set --splits test` 等评测参数。每个模型独立保存命令、输入指纹、进度日志、逐题分数、摘要与完成校验值。已完成的模型按哈希跳过，中断的模型由原评测器续算。本轮共新增 113,556 条题目与模型的打分记录。

`status.json` 表示队列状态。收齐全部模型后自动运行 `"$py" -B "$code/analyze.py"`。它会检查题目、候选及其顺序、每个分数、金标、正式计数、所有映射和 Llama / FB15k-237 原有配对结果。只有最终核验成功才写入队列的 `complete` 状态。输出分别放在 `$run/baseline`、`$run/available` 和 `$run/evidence`，发布时仅从相应目录取回汇总文件及 `history/`。
