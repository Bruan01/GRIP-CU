# 平均输入 Token 统计完成

完成时间：2026-12-01（Asia/Shanghai）

## 统计口径

使用 guardenv 对本地 Qwen2.5-7B-Instruct 与 Llama-3.1-8B-Instruct tokenizer 做 CPU-only 统计，没有加载模型权重，也没有调用 GPU。测试集问题字段在 GRIP processed record 中是 `questions` 数组；逐题结构为 `[question_text, roots]`，实际 `no_graph_context=True` 评测仅使用 `question_text`。

本次分别保存：

- `avg_raw_tokens`：原始问题文本，按默认 special token 规则编码。
- `avg_chat_template_tokens`：用户给出的 user-only chat template 口径。
- `avg_grip_standard_user_content_tokens`：复刻 GRIP `run_llm.py` 的报告口径，即先按 `StandardEvalDataset` 生成 user content，再执行 `tokenizer.encode(user_content)`；不含 system/chat wrapper。
- `avg_actual_sccl_inference_input_tokens`：复刻当前 SC-CL 直接评测实际输入，包含 GRIP system prompt、`GRIPEvalDataset` 问题模板、`<answer>[answer]</answer>`、模型 chat template 和 generation prefix，并按 `GRIPEvalDataset` 的 BOS 规则计数。

## 八组统计结果

以下每格为“GRIP user-content 报告口径 / 当前 SC-CL 完整实际输入口径”：

| 基座 | NELL23K | CoDEx-M | FB15K237-2 | WN18RR |
|---|---:|---:|---:|---:|
| Qwen-7B | 160.68 / 193.68 | 124.27 / 157.27 | 155.62 / 188.62 | 156.01 / 189.01 |
| Llama-8B | 160.21 / 214.21 | 124.67 / 178.67 | 152.61 / 206.61 | 155.69 / 209.69 |

与当前稿件转录的 GRIP 原始表格相比，user-content 口径的 Qwen 数值为 NELL 160.68（原文 160.80）、CoDEx-M 124.27（124.21）、FB15K237-2 155.62（标准 FB15K237 155.74）；Llama 分别为 160.21（160.33）、124.67（124.61）、152.61（152.75）。差值均在 0.06–0.14 token 范围。当前稿件的 GRIP 文献表没有 WN18RR 行；本地 Qwen 的 156.01 是 WN18RR 测试集实测值，不能直接当作稿件中的已发表引用值。

## 重要实现核对

guardenv Transformers 版本为 5.20.1。该版本 `apply_chat_template(..., tokenize=True)` 返回 `BatchEncoding`；直接使用 `len(result)` 会得到字段数 2，而不是 token 数。本脚本显式读取 `result["input_ids"]`，并通过样本断言验证批量统计路径。用户给出的脚本还假设每个 question 是字典字段；本仓库数据是标准 GRIP graph record，故按真实结构读取。

## 产物

- 脚本：`11_paper/tools/count_input_tokens.py`
- JSON：`11_paper/artifacts/input_token_stats_20261201/input_token_stats.json`
- CSV：`11_paper/artifacts/input_token_stats_20261201/input_token_stats.csv`

JSON 中记录了八个数据集/基座组合的题数、输入文件 SHA256、本地 tokenizer 路径和 SHA256、四种 token 统计口径、GRIP 评测模板源文件 SHA256，以及与现有文献表数值的差值。没有修改 Table 1 或 `table_sources.json`。
