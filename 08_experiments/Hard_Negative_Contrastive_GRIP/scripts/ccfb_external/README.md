# 固定题集上的外部基线

[本批已核验结果](../../results/archive/ccfb_external_seed2026/README.md) · [上一轮权重和题集清单](../ccfb_stage1/inputs.json) · [上一轮判分协议](../ccfb_stage1/README.md)

本批实验检验在已有图谱的固定候选关系预测任务上，图嵌入、实体文本分类器、无微调语言模型能达到什么水平。已有 B1、Soft-Mix 和控制组全部沿用 Stage 1 预测。只训练新增的图嵌入和实体对分类器。全部比较固定 seed 2026，不按测试分数选择设备、训练轮次或超参数。

## 题目与判分

- 用 SHA-256 核对四份完整输入。训练只读取图中训练边。验证集选出最早取得最高候选 Micro EM 的轮次。训练结束后载入该轮权重，在固定测试题上打分。未搜索训练超参数。
- WN18RR 每题 11 个候选，其余数据集 10 个。使用原始候选次序，最高分并列取最靠前者。NELL23K 只读对齐文件，保存全部 4,944 条，正式统计排除 `nell23k:test:4943`。另外三个数据集保留全部正式题，FB15k-237 采用 10,000 题版本。
- 训练标签取图中不同的关系文本。FB15k-237 的 237 个关系 ID 对应 233 种训练文本。原始 ID 指向相同文本时共享模型分数。按官方归一化规则计算 Top-1 EM。Relation-Macro EM 按测试中出现的原始关系 ID 等权平均，NELL23K 用答案关系分组。MRR 与 Hits@3 按未归一化金标在题面候选中的名次算。
- 给定候选的 Top-1 与全关系排名、实体补全、过滤排名对应不同的任务。模型接收的信息也有差别。下表列出各自可见的输入。外部方法为按本项目题集实现的适配版本，不宣称复现原文表中分数。

| 方法 | 使用的信息 | 约定 |
| --- | --- | --- |
| 首项、训练频次 | 候选次序，或训练边的关系频次 | 两个独立诊断，均不看实体 |
| [ComplEx](https://arxiv.org/abs/1606.06357) | 训练图、实体 ID 与候选关系 | 256 维复数嵌入，头尾双向全实体交叉熵，[N3 正则](https://arxiv.org/abs/1806.07297) 0.005，Adagrad 0.1，至多 100 轮 |
| [RotatE](https://arxiv.org/abs/1902.10197) | 训练图、实体 ID 与候选关系 | 256 维，间隔 12，温度 1，交替替换头尾，每正例抽 64 个实体并屏蔽训练正例。Adam 0.001，第 75 和 120 轮后各乘 0.2，至多 150 轮 |
| [KG-BERT(b)](https://github.com/yao8839836/kg-bert) 适配 | 有序的头尾实体文本 | 本地 BERT-base-uncased 分类全部训练关系，推理时取题面候选 logits。最大长度 128，批量 32，AdamW 5e-5，权重衰减 0.01，预热 10% 后线性衰减，最多 20 轮，每轮验证，连续 3 次未提高停止。原作者示例使用 cased 权重与不同长度 |
| 无适配器的 Qwen、Llama | 问题与候选，另设训练子图上下文组 | 分别加载 Qwen2.5-7B-Instruct 与 Llama-3.1-8B-Instruct。原有脚本执行 Greedy 和 Closed-Set，均无 LoRA |

两个图嵌入模型每批 1,024 条，在第 1 轮和每个 5 的倍数轮次验证，连续 6 次未提高停止。按训练节点 ID 表示实体。任一端点未见时用训练实体嵌入均值替代相应端点，所有问题均计分。分层计数保存在 `endpoint_coverage`。

### 语言模型输入与检验

复用 [GRIP](https://arxiv.org/abs/2511.07457) 的题目模板、图序列化及有向邻居采样函数。上下文组以题中两个已知实体为根，向外最多 3 跳，每跳至多 5 个节点。用种子、数据集和题号的哈希固定抽样。取诱导子图中的训练边，保留平行边，去掉查询实体对两个方向的直连边。用固定种子洗牌后保留序列化长度不超过 2,048 个 UTF-8 字节的完整边前缀。存下每题训练边索引和渲染哈希，两个骨干共用同一子图。该采样规则为本批适配。无上下文组保持原始提示。

解码前使用对应骨干的分词器验证完整输入。Greedy 为回答预留 1,000 个词元，Closed-Set 按最长候选与前缀的词元总数检查。任何一题超过模型或分词器的长度上限时，任务报出题号和长度并停止，不会截断问题或删题。完成记录中的 `token_budget` 保存本次检查的上限与最大长度。

Greedy 关闭采样，最多生成 1,000 个词元，按官方答案标签抽取。Closed-Set 调用原 `score_candidates` 对候选续写的词元对数概率取平均，不计提示、闭合标签、填充和 EOS。两种解码分别与相同解码的 B1、Soft-Mix 比较。纯排序方法只比较 Closed-Set。语言模型只对同一骨干配对。

服务器的 `audit.py` 读取 Stage 1 原始逐题文件，校验文件哈希、物理行数、题号、题面、目标、候选顺序与判分。以 **Stage 1 方法减去外部方法** 计算差值。复用上一轮的 10,000 次题目级配对 bootstrap、95% 区间与双侧精确 McNemar 检验。Macro 只作描述。单种子结果不覆盖训练随机性，各项 p 值未经多重比较校正。CPU 复算只报告点估计。独立保留所有设备结果，正式配对优先采用原服务器流程中通过审计的输出。

## 运行与检查

以下命令从 `08_experiments/Hard_Negative_Contrastive_GRIP` 执行。正式 GPU 流程依赖原 GRIP 环境、模型缓存、完整数据与 Stage 1 原始证据。GitHub 只存代码和汇总。缺少数据时仍可用 Python 3.11 以上的标准库检查已发布数字。

```bash
python3 -B scripts/ccfb_external/verify_snapshot.py
```

在具有完整数据的计算节点上，运行以下命令。首次启动前核对 GPU 使用情况。队列在剩余空间低于 8 GiB 时停止派发新任务。

```bash
PY="$PWD/../RecurrentGRIP/v1_1_nell23k_first_2026-08-29/grip-exp/.venv/bin/python"
"$PY" -B scripts/ccfb_external/test_external.py
"$PY" -B scripts/ccfb_external/common.py
"$PY" -B scripts/ccfb_external/prior.py
tmux new-session -d -s ext-rest-2026 "cd '$PWD' && exec '$PY' -B -u scripts/ccfb_external/continue_queue.py"
```

`continue_queue.py` 等待已启动的同名阶段释放锁，按 kge、llm、bert 顺序串行运行。每阶段可单独运行 `run_queue.py kge` 等命令。已完成任务通过代码、数据、权重与预测校验后跳过，补做审计。语言模型可按题号续跑。图嵌入和 BERT 仅保存最优验证权重，未完成的训练从固定种子重新开始，不从中间轮次恢复。状态与日志位于 `results/runs/ccfb_external_seed2026/`。每项任务以 `complete.json` 标明预测完成，以 `audit.json` 标明原始文件配对完成，具体失败项见各阶段 JSON。

### CPU 独立复算

原始 3090 队列使用提交 `13d989d` 的 GPU 入口。后续 CPU 入口沿用同一训练和验证函数，增加设备与输出目录参数。CPU 端用 Python 3.12、PyTorch 2.14.0 和两个计算线程。输入路径可改，必须匹配冻结文件的逐字节哈希。以下命令中 `DATA` 为按数据集分目录存放评测文件的路径，`OUT` 为独立的 CPU 输出目录。

```bash
inputs=(--wn18rr "$DATA/wn18rr/recurrent_relation_prediction_full.json"
        --fb15k237 "$DATA/fb15k237/recurrent_relation_prediction_full.json"
        --codexm "$DATA/codexm/recurrent_relation_prediction_full.json"
        --nell23k "$DATA/nell23k/recurrent_relation_prediction_full.aligned.json")
nice -n 15 python3 -B scripts/ccfb_external/cpu_queue.py --output "$OUT" "${inputs[@]}"
python3 -B scripts/ccfb_external/cpu_report.py --cpu "$OUT" "${inputs[@]}"
python3 -B scripts/ccfb_external/verify_snapshot.py
```

`cpu_report.py` 复核预测、验证轨迹、最佳权重及逐关系计数。发布快照时只纳入通过检查的已完成项。OFA 与 GOFA 仍需单独核对[官方 OFA 实现](https://github.com/LechengKong/OneForAll)及 [GOFA 权重和推理环境](https://github.com/JiaruiFeng/GOFA)，本批队列未包含这两个方法。
