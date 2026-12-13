# GRIP-CU 论文故事重构与定稿执行计划（2026-12-13）

> **定位**：本文整合截至 **2026-12-01** 已全部完成的 8/8 跨骨干主实验与 5 项补充验证（P0·1、P0·2、P1·3 独立确认集、P1·4 Llama WN 强 B1、P2·5 Qwen FB 教师置换对照），将原初稿（`codex/grip-cu-manuscript` 分支 `manuscript/GRIP-CU.tex`、`GRIP-CU_中文版.tex`）从“增量加技巧的实验报告”重构为**“问题驱动、机制闭环、正负证据统一”的 CCF-B（CIKM / ECML-PKDD / COLING / EMNLP）冲刺稿**。
>
> **操作边界**：本计划仅整理叙事重构、证据整合、零重训低成本补强与定稿排期；**文档提交本身不触发任何 GPU 重训**。

---

## 1. 现状诊断：为什么现有初稿“数据很硬，但故事性不足”？

截至 2026-12-01，项目在服务器 `/home/ubuntu2/linkc/ltw-lkc/GRIP-CU/08_experiments/Hard_Negative_Contrastive_GRIP/` 上已积累了极高规范度的实证证据，但 `codex/grip-cu-manuscript` 上 11 月 28 日的初稿存在四个叙事短板：

1. **像实验记录，不像问题驱动的论文**：旧稿摘要和引言以“我们加了一个对比损失 + 汇报各项数字”平铺直叙，缺少一个能一眼抓住审稿人的核心科学矛盾与反直觉发现。
2. **命名与旧卖点被自己的高标准消融拆台**：
   - 早期图结构负例（`path_local` / `tail_range`）已在 H2 审计中证伪；
   - 按题自适应权重（`Calibrated λ_q`，即原名 `GRIP-CU` 中的 `CU`）在 WN18RR 上输给同均值常数权重（`77.15%` vs `81.08%`, `p=6.35e-12`），在 NELL/FB 上随机打乱亦无一致掉点（`p=0.162 / 0.277`）；
   - 12 月 1 日刚完成的 FB15k-237 教师置换对照（P2·5）显示：随机打乱 3 个教师引导负例的 `teacher_shuffled`（`90.84%`）反而显著超过 `Soft-Mix`（`90.36%`, `p=0.0434`），而纯 `Top-9 Hard`（`92.14%`）显著超过两者（`p=3.12e-7`）。
   - 如果继续按“提出新采样器 Soft-Mix / 新加权器 GRIP-CU”来包装，审稿人会直接指出*组件消融不支持方法主张、新颖性不足*。
3. **11 月 27 日～12 月 1 日最具爆点的 5 项补实验尚未写进稿件**：特别是 **P0·2 与 P1·3 彻底推翻了旧稿关于“对比训练伤害长尾关系”的误判**——旧稿只看到自由生成 Relation-Macro EM 下降 `-8.82 pp`（`77.59% → 68.77%`），但新实验证明同一组权重在闭集候选打分下 Relation-Macro 反而**暴涨 `+24.44 pp`**（`60.33% → 84.77%`），且自由生成候选外错答中有 **`71.6%`（752/1,050）的金标早已排第 1**！这一发现也在 10,458 题零重叠独立确认集上精确复现（`+23.32 pp`、`70.8%`）。
4. **相关工作缺关键理论锚点**：尚未与序列级对比问答先例（Dua et al., EMNLP 2021）以及 2024–2026 年 LLM 对比微调中的 **Likelihood Displacement（似然偏移 / 概率泄漏，Razin et al., 2024 等）** 文献建立直接对话。

---

## 2. 核心故事线重构方案

### 2.1 更名与候选题目

- **方法 / 项目正式稿更名**：弃用易被质疑“CU 已被证伪”的 `GRIP-CU`，正式稿建议命名为 **C-GRIP**（*Contrastive Tuning for In-Parameter Graph Reasoning*）或直接以研究问题命名（不强造缩写，更贴近 EMNLP/CIKM 机制分析与方法论文风格）。
- **候选题目（三选一）**：
  1. **推荐（机制发现 + 方法，最契合 EMNLP / COLING / CIKM）**
     - EN: *Memorizing Graphs Is Not Discriminating Relations: Candidate-Contrastive Tuning and the Generative Leakage Trade-Off in Parametric Graph Reasoning*
     - CN: 《记住图不等于分清关系：参数内图推理的候选对比微调与生成泄漏权衡》
  2. **稳健方法与分析型（最契合 ECML-PKDD / CIKM）**
     - EN: *Beyond Token-Level SFT in Parametric Graph Memory: Candidate-Contrastive Fine-Tuning, Out-of-List Leakage, and Negative-Selection Regimes*
     - CN: 《超越词元级微调的参数化图记忆：候选对比训练、候选外泄漏与负例选择边界》
  3. **极简直击型**
     - EN: *Bridging the Discrimination–Generation Gap in In-Parameter Knowledge Graph Reasoning*
     - CN: 《弥合参数内知识图谱推理中的判别—生成鸿沟》

### 2.2 四拍叙事弧（将全部正负实验串为单一紧凑逻辑）

```mermaid
flowchart LR
    A["第一拍：悖论立题<br/>S1 记住图 ≠ S2 分清关系<br/>WN 崩溃 42–55% / FB 闭集仅 49.4%"] --> B["第二拍：极简干预与四项假设<br/>固定 S1 叠加候选 InfoNCE<br/>受控检验 H1–H4（目标/泄漏/挖掘/加权）"]
    B --> C["第三拍：硬核全胜与排干扰<br/>2骨干×4图谱 8/8 全胜<br/>独立S1 / 强B1 / 等时B1 / 10458独立确认集"]
    C --> D["第四拍：三大机制反转（全文高潮）<br/>1. 判别暴涨+42pp vs OOV泄漏（长尾伪退化反转）<br/>2. 拆穿加权与弱混合迷信（浓度阈值）<br/>3. 成本前沿与零重训推理回收"]
```

#### 第一拍：抛出核心悖论——“参数记住了图，但决策边界并未形成”
- GRIP 两阶段范式（S1 图内化 + S2 答案生成 SFT）能够将图谱写入 LoRA 权重，但 S2 的词元级交叉熵只抬高金标答案似然，**从未显式拉开易混淆关系之间的相对边际**。
- **双铁证**：
  - 在关系高度细粒度的 WN18RR 上，纯生成基线 `B1` 崩至 `55.14%`（Qwen）与 `42.60%`（Llama）；即使按原论文协议扩训至 5 轮损失早停（`strong_b1`），Llama 依然停在 `42.72%`。
  - 在 Llama FB15k-237 上，纯生成 `B1` 的序列级候选打分 Top-1 仅 `49.43%`（MRR `0.6334`），说明自由生成得分依赖脆弱的表面续写惯性，而非校准的关系判别面。
- **中心研究问题**：在参数内图推理的 S2 阶段引入序列级候选对比监督，究竟在多大程度上重塑了关系判别能力？这种增益是源于对比目标本身、教师困难负例挖掘还是实例加权？同时，它会给自由生成带来何种系统性代价？

#### 第二拍：极简方法与四项受控假设（H1–H4）
- **极简核心目标**：保持 S1 权重、优化器状态与生成数据完全一致，在可匹配训练图的关系 QA 上叠加长度归一化续写对数概率上的 InfoNCE 损失（公式沿用原稿 Eq. 1–4），负例池严格仅使用训练图过滤（零验证/测试泄漏）。
- **把“争议组件”转为科学检验轴（关键叙事技巧）**：不再将 `Soft-Mix` 或 `Calibrated λ_q` 包装成“缺一不可的必胜技巧”，而是明确定义四项受控假设：
  - **H1（对比目标有效性）**：候选对比损失是否跨骨干、跨数据集普遍减少候选内关系混淆？
  - **H2（判别—生成张力 / 似然偏移）**：对比推斥是否会诱发候选外概率泄漏（OOV Drift），从而在自由生成中掩盖真实判别增益（尤其是长尾关系）？
  - **H3（负例选择机制与浓度阈值）**：教师混淆引导何时真正优于均匀/随机有效负例？混合比例与关系池规模/噪声如何决定 `Top-K Hard` vs `Soft-Mix` vs 随机置换的胜负？
  - **H4（实例级不确定性加权）**：按题分配对比权重 $\lambda_q$ 是否优于同均值固定尺度 $\lambda$？

#### 第三拍：8/8 跨骨干全胜 + 四重排干扰防线
- 2 骨干 × 4 图谱 **8/8 全部超过同条件本地 `B1`，且 8/8 全部超过原 GRIP 论文报告值**（所有 Llama 4 组经 Holm 校正 `p < 0.004`）。
- 一次性堵死四类经典审稿人质疑：
  1. **非起点偶然**：Qwen WN18RR 独立 S1（`seed2027`）复现 `+29.04 pp`（`51.08% → 80.12%`）。
  2. **非弱基线欠拟合**：Llama WN18RR 按原论文 5 轮/0.15 阈值早停的 `strong_b1` 仅 `42.72%`，仍落后对比 S2 `+31.17 pp`（`p = 1.46e-210`）。
  3. **非单纯多算力红利**：Qwen FB15k-237 等 S2 时间预算 `B1`（18,928s，354 步）早早过拟合，验证选中第 117 步测试 `89.61%`，仍低于对比 S2 `90.36%`（`+0.75 pp, p = 0.011`）。
  4. **非开发集过拟合**：在 10,458 题零历史重叠 FB15k-237 独立确认集上完整复现自由生成增益（`+1.71 pp, p = 3.50e-5`）与闭集判别暴涨（`+43.05 pp`）。

#### 第四拍：三大机制反转（全篇核心学术增量）
1. **反转一：判别力暴涨 vs. 自由生成“候选外概率泄漏”，破解长尾“伪退化”假象**
   - 对比训练在 8/8 设置上全部大幅压缩候选内错误（降幅 30%～77%），却在 7/8 设置上推高候选外错答（Llama FB 暴增 6.5 倍：`161 → 1,050`）。
   - **表面假象**：在 Llama FB15k-237 上，自由生成 Micro EM 仅涨 `+1.25 pp`（确认集 `+1.71 pp`），而 Relation-Macro EM 反而**暴跌 `-8.82 pp`**（确认集 **`-8.98 pp`**）——旧稿据此误以为对比训练牺牲了长尾关系。
   - **真相揭晓**：对**完全相同的权重**改用闭集候选打分后，Micro Top-1 飙升至 **`91.71%`**（确认集 **`92.44%`**，较 B1 暴涨 `+42.28 / +43.05 pp`，MRR `0.633 → 0.954`），更关键的是 **Relation-Macro Top-1 暴涨 `+24.44 pp`**（`60.33% → 84.77%`；确认集 `+23.32 pp`：`61.37% → 84.69%`）！
   - **铁证定位**：自由生成 OOV 错答中 **`71.6%`（752/1,050，主测）与 `70.8%`（701/990，确认集）的金标在闭集打分中已经排第 1**。真实错例审计清晰呈现两类泄漏形态（呼应对比微调的 Likelihood Displacement 机制）：
     - *表面/同义改写漂移*（579 条）：如 `fb15k237:test:10305` 将 `Executive Producers of a Film` 少输出一个 `s` 变为 `Executive Producer of a Film`；`fb15k237:test:4229` 将 `International Organizations and Member States` 改写为 `Member States of an Organization`；另有 66 条一次列举多个候选（63 条含金标）。
     - *全局词表串台*（470 条）：生成了训练图中合法但不在本题 10-way 列表中的其他规范关系（如 `fb15k237:test:9208`、`339`、`14778`）。
2. **反转二：拆穿“按题校准加权”与“弱混合教师挖掘”的迷信，定位真实增益引擎**
   - **H4 证伪（尺度有效，逐题加权无效）**：WN 固定常数均值 $\lambda=0.5004$ 反杀 `Calibrated` `+3.92 pp`；NELL/FB 打乱权重无显著劣化 → **贡献来自全局对比力度，而非实例级不确定性重加权**。
   - **H3 边界（负例浓度阈值 + 池洁净度）**：
     - 早期图结构负例（`path_local` / `tail_range`）偏离模型真实的列表内混淆空间；
     - 在大且洁净的 FB15k-237（232 有效负例）上，仅混 3 个教师负例的 `Soft-Mix`（`90.36%`, OOV `460`）反而输给**教师分数随机置换对照 `teacher_shuffled`（`90.84%`, OOV `385`, `p = 0.0434`）**，而**全难例 `Top-9 Hard`（`92.14%`, OOV `279`）显著碾压 `teacher_shuffled`（`+1.30 pp, p = 3.12e-7`）**；
     - 在词面噪声高的 NELL23K 上，`Top-9 Hard`（`87.60%`, OOV `286`）反而逊于 `Soft-Mix`（`88.35%`, OOV `229`）。
     - **统一结论**：增益的主引擎是**序列级候选对比目标本身**；教师挖掘仅在“大关系池 + 洁净标签 + 足够高难例浓度（Top-K）”区域稳定超越无教师随机采样，稀释混合（3/9）既耗费数小时教师打分又可能不如随机选择。
3. **反转三：实践选型准则（免教师低成本路线 + 推理端零训练 OOV 回收）**
   - 小池（如 WN18RR，中位池 10，K=9 覆盖 90%）或低预算场景：可直接省去教师训练与离线打分（省去 0.3–7.7 小时），仅靠训练图过滤的均匀/随机负例即可获得主体收益。
   - 大洁净池（如 FB15k-237）：追求极限自由生成精度可选 `Top-9 Hard`（`92.14%`）；若推理场景允许访问候选列表，直接以对比微调模型的长度归一化候选似然打分/受限解码替代无约束贪心生成，可**零重训回收 `7+ pp` 的 OOV 泄漏损失并彻底消除长尾退化**。

---

## 3. 完整实证数据总账（已核验，可直接入稿）

### 表 A：主结果与误差迁移（2 骨干 × 4 图谱，seed2026，固定 3 轮 S2，自由生成 EM）

| 骨干 | 数据集 | 题数 | 论文 GRIP | 本地 B1 | Soft-Mix | Δ vs B1 (pp) | 候选内错误 B1→SM | 候选外错误 B1→SM | McNemar p |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Qwen2.5-7B | FB15k-237 | 10,000 | 88.75 | 88.96 | **90.36** | +1.40 | 809 → 504 | 295 → 460 | `3.72e-6` |
| Qwen2.5-7B | WN18RR | 3,134 | 64.30* | 55.14 | **88.83** | +33.70 | 1,406 → 324 | 0 → 26 | `9.09e-262` |
| Qwen2.5-7B | NELL23K | 4,943 | 87.74 | 87.78 | **88.35** | +0.57 | 409 → 347 | 195 → 229 | `0.136` |
| Qwen2.5-7B | CoDEx-M | 10,311 | 94.42 | 94.22 | **96.24** | +2.02 | 425 → 300 | 171 → 88 | `3.41e-28` |
| Llama-3.1-8B | FB15k-237 | 10,000 | 77.79 | 83.17 | **84.42** | +1.25 | 1,522 → 508 | 161 → 1,050 | `3.60e-3`† |
| Llama-3.1-8B | WN18RR | 3,134 | 63.26* | 42.60 | **73.90** | +31.30 | 1,783 → 736 | 16 → 82 | `1.57e-198`† |
| Llama-3.1-8B | NELL23K | 4,943 | 77.40 | 84.73 | **90.09** | +5.36 | 649 → 260 | 106 → 230 | `9.30e-27`† |
| Llama-3.1-8B | CoDEx-M | 10,311 | 91.58 | 92.54 | **96.05** | +3.51 | 728 → 330 | 41 → 77 | `1.45e-54`† |

> 注：`*` 表示原 GRIP 论文 WN18RR 五次均值；`†` 表示 Llama 四组经 Holm 多重检验校正后均满足 `p < 0.004`。已完成的额外 Qwen 种子（NELL seed2027: `86.65% → 87.50%` (+0.85 pp)；WN seed2027 同 S1: `51.18% → 86.25%` (+35.07 pp)）在正文/附录完整披露。

### 表 B：判别—生成鸿沟与独立确认集复现（Llama-3.1-8B / FB15k-237，完全相同权重）

| 评测维度 | 主测试集（10,000 题，218 关系）B1 → SM | Δ (pp) | 零重叠确认集（10,458 题，220 关系）B1 → SM | Δ (pp) |
| --- | --- | ---: | --- | ---: |
| 自由生成 Micro EM | `83.17% → 84.42%` | **+1.25** `[+0.40, +2.10]` | `84.05% → 85.76%` | **+1.71** `[+0.89, +2.51]` |
| **自由生成 Relation-Macro EM** | `77.59% → 68.77%` | **−8.82** | `76.77% → 67.79%` | **−8.98** |
| **闭集候选打分 Micro Top-1** | `49.43% → 91.71%` | **+42.28** `[+41.26, +43.33]` | `49.39% → 92.44%` | **+43.05** `[+42.05, +44.07]` |
| **闭集候选打分 Relation-Macro Top-1** | `60.33% → 84.77%` | **+24.44** | `61.37% → 84.69%` | **+23.32** |
| 闭集 MRR / Hits@3 | `0.6334 → 0.9536` / `68.98% → 99.02%` | +0.3202 / +30.04 | `0.6353 → 0.9576` / `69.67% → 99.10%` | +0.3223 / +29.43 |
| 自由生成 OOV 错答中金标打分排第 1 | `40/161 (24.8%)` → **`752/1,050 (71.6%)`** | — | `55/191 (28.8%)` → **`701/990 (70.8%)`** | — |

> 服务器证据：`results/runs/ccfb_supplement_llama_fb15k237_seed2026/` 与 `results/runs/ccfb_confirm_llama_fb15k237_seed2026/`（确认集 `evaluation_sha256: 800f04da5011369d...`）。

### 表 C：机制消融与排干扰对照汇总（对应旧评审问题 C001–C004）

| 对照编号 | 骨干 / 数据集 | 比较双方（左 → 右） | 左 EM | 右 EM | Δ (pp) | 统计显著性与关键变化 | 回答的问题 |
| --- | --- | --- | ---: | ---: | ---: | --- | --- |
| P1·4 | Llama / WN18RR | 强 B1（5 轮/0.15 早停）→ Soft-Mix | 42.72% | 73.90% | **+31.17** | `p=1.46e-210`（1,071 改对 / 94 改错） | 排除 B1 欠拟合（C004） |
| W-S1 | Qwen / WN18RR | 独立 S1（seed2027）B1 → Soft-Mix | 51.08% | 80.12% | **+29.04** | 957 改对 / 47 改错 | 排除单起点偶然性 |
| T-B1 | Qwen / FB15k-237 | 等 S2 时间预算 B1（354 步选 117）→ Soft-Mix | 89.61% | 90.36% | **+0.75** | `p=0.01105`（462 / 387） | 排除单纯 S2 算力红利 |
| P2·5a | Qwen / FB15k-237 | Soft-Mix → `teacher_shuffled`（置换 3 教师负例） | 90.36% | **90.84%** | **+0.48** | `p=0.0434`，OOV `460 → 385` | 弱混合教师不如随机（C002） |
| P2·5b | Qwen / FB15k-237 | `teacher_shuffled` → `Top-9 Hard` | 90.84% | **92.14%** | **+1.30** | `p=3.12e-7`，OOV `385 → 279` | 高浓度教师难例显著有效（C002） |
| T9-N | Qwen / NELL23K | Soft-Mix → `Top-9 Hard` | **88.35%** | 87.60% | −0.75 | OOV `229 → 286` | 噪声池上全难例反增 OOV |
| W-Fix | Qwen / WN18RR | `Calibrated λ_q` → 固定均值 `λ=0.5004` | 77.15% | **81.08%** | **+3.92** | `p=6.35e-12`（223 / 100） | 证伪按题不确定性加权 |
| W-Shf | Qwen / NELL, FB | `Calibrated λ_q` → 随机打乱权重 | 88.39 / 90.46 | 88.14 / 90.67 | −0.24 / +0.21 | `p=0.162 / 0.277`（均不显著） | 确认逐题权重无稳定增益 |

---

## 4. 低成本收尾实验清单（零大模型重训！）

> **服务器现实约束（2026-12-12 实测）**：单卡 RTX 3090（可用显存 `23.30 / 23.56 GiB`，PyTorch CUDA 正常，仅 `nvidia-smi` 有 NVML 版本不匹配告警，显存记录改用 `torch.cuda.max_memory_allocated()`）；根分区 `/` 仅剩 **`20 GB`**。以下 P0 实验为**纯推理、零重训**，仅写小型 JSON/JSONL，完全不需要训练空间。

### P0（唯一强烈建议必补，高杠杆封神）：补齐其余 7 组 `(B1, Soft-Mix)` 现成权重的闭集候选打分

目前已核实磁盘上**全部 8 组最终 `(B1, Soft-Mix)` LoRA adapter 均完整保留**，无需任何重训，直接复用 `eval_listed_decode.py` / 候选打分脚本跑完剩余 7 组即可凑齐 **2 骨干 × 4 图谱完整 8/8 的 `Greedy EM` vs `Closed-Set Top-1`（Micro + Relation-Macro + OOV 金标排第 1 比例）矩阵**：

| 序号 | 骨干 / 数据集 | 已有 B1 Adapter 路径（相对 `results/runs/`） | 已有 Soft-Mix Adapter 路径（相对 `results/runs/`） | 状态 |
| --- | --- | --- | --- | --- |
| 1 | Llama / FB15k-237 | `ccfb_llama3_1_seed2026/fb15k237/b1/b1/adapter` | `ccfb_llama3_1_seed2026/fb15k237/soft_mix_1/listed/adapter` | ✅ 已完成（主测 + 10,458 确认集） |
| 2 | Llama / WN18RR | `ccfb_llama3_1_seed2026/wn18rr/b1/b1/adapter` | `ccfb_llama3_1_seed2026/wn18rr/soft_mix_1/listed/adapter` | ⏳ 待跑纯推理 |
| 3 | Llama / NELL23K | `ccfb_llama3_1_seed2026/nell23k/b1/b1/adapter` | `ccfb_llama3_1_seed2026/nell23k/soft_mix_1/listed/adapter` | ⏳ 待跑纯推理 |
| 4 | Llama / CoDEx-M | `ccfb_llama3_1_seed2026/codexm/b1/b1/adapter` | `ccfb_llama3_1_seed2026/codexm/soft_mix_1/listed/adapter` | ⏳ 待跑纯推理 |
| 5 | Qwen / FB15k-237 | `fb15k237_three_configs_seed2026/b1_seed2026/b1/adapter` | `fb15k237_three_configs_seed2026/soft_mix_1/listed/adapter` | ⏳ 待跑纯推理 |
| 6 | Qwen / WN18RR | `wn18rr_three_configs_seed2026/b1_seed2026/b1/adapter` | `wn18rr_three_configs_seed2026/soft_mix_1/listed/adapter` | ⏳ 待跑纯推理 |
| 7 | Qwen / NELL23K | `paper_v2_nell23k/b1_seed2026/b1/adapter` | `paper_v2_nell23k/hpo_budget60_seed2026/trial_001/listed/adapter` | ⏳ 待跑纯推理 |
| 8 | Qwen / CoDEx-M | `codexm_three_configs_seed2026/b1/b1/adapter` | `codexm_three_configs_seed2026/soft_mix_1/listed/adapter` | ⏳ 待跑纯推理 |

**加分顺手项（纯 CPU，10 分钟）**：
- 对 Qwen FB15k-237 的 `Top-9 Hard`（`ccfb_top9_seed2026/fb15k237`）与 `teacher_shuffled`（`ccfb_fb_teacher_shuffle_seed2026`）也顺手跑一次闭集打分 + Relation-Macro EM，检查 `Top-9 Hard` 降低 OOV（`460 → 279`）时是否同步修复了自由生成的长尾宏平均。
- 对全 8 组已有自由生成预测统一补算 **Relation-Macro EM** 与 **OOV 三分拆解**（表内其他规范关系 / 未映射文本 / 空抽取），确保所有数据集口径完全一致。

### P1（可选，视截稿时间与空间清理情况决定）
- **历史过期检查点清理**：在确认上述 8 组主 adapter 与预测文件已校验哈希归档后，按既有清理规范优先归档/移除 2026 年 9 月～10 月已被替代的早期 `trainer_listed/checkpoint-240` 滚动断点，把服务器可用空间从 `20 GB` 释放回 `150+ GB`（同时服务本篇复现包整理与第二篇 `TG-Plan` P0 启动）。
- **不建议新增的耗时重训**：不再恢复旧 3/5-seed 四分支大队列，也不在截稿前仓促改动训练框架做新算法；把全部精力投入**机制闭环 + 顶会级叙事与图表打磨**。

---

## 5. 现有稿件（`GRIP-CU.tex` / `GRIP-CU_中文版.tex`）逐节重写蓝图

### 5.1 英文 Abstract 重写样稿（供直接替换 `manuscript/GRIP-CU.tex`）

> In-parameter knowledge graph (KG) reasoning fine-tunes language models to memorize graph structure in lightweight adapters (Stage~1) and generate query answers (Stage~2). However, standard token-level answer supervision increases gold-label likelihood without explicitly enforcing inter-relation decision boundaries. We study adding a sequence-level candidate contrastive objective over length-normalized relation continuations during Stage~2, starting from identical Stage~1 adapters and training-graph-filtered negative pools. Across four KG benchmarks (FB15k-237, WN18RR, NELL23K, and CoDEx-M) and two LLM families (Qwen2.5-7B-Instruct and Llama-3.1-8B-Instruct), candidate-contrastive tuning improves greedy free-generation exact match (EM) in all eight matched comparisons over generation-only fine-tuning (B1)—including +33.70 and +31.30 percentage points (pp) on WN18RR, where a loss-stopped 5-epoch Llama baseline still trails by 31.17~pp and an independent Qwen initialization retains +29.04~pp. Crucially, fine-grained error and scoring audits reveal a striking **discrimination--generation trade-off**: while contrastive training sharply reduces in-list relation confusions across all settings, it induces out-of-list generative leakage (rising 6.5$\times$ on Llama FB15k-237, from 161 to 1,050 errors) that masks underlying gains and causes an apparent $-8.82$~pp drop in greedy relation-macro EM. Evaluating the exact same weights via closed-set candidate scoring reverses this drop into a $+24.44$~pp relation-macro gain ($60.33\% \to 84.77\%$) and lifts micro accuracy to $91.71\%$ ($+42.28$~pp over B1), with $71.6\%$ of greedy out-of-list errors already ranking the gold relation first—an effect replicated on a 10,458-question zero-overlap confirmation set ($92.44\%$ closed-set Top-1; $+23.32$~pp macro gain). Finally, controlled permutation and weighting ablations falsify per-query adaptive weighting and show that weak teacher-guided mixing underperforms random teacher permutation on FB15k-237 ($90.36\%$ vs.\ $90.84\%$), whereas concentrated hard-negative mining (Top-9) excels on clean large relation pools ($92.14\%$) but increases drift on noisier schemas. Our findings establish both the power and the boundary conditions of contrastive Stage~2 tuning for parametric KG reasoning.

### 5.2 Introduction 必写的三条 Contributions

1. **Systematic Cross-Backbone Characterization of Candidate-Contrastive Stage-2 Tuning**：在严格控制同一 S1 权重、优化器、生成预算和零测试泄漏过滤协议下，于 2 个模型家族 × 4 个知识图谱完成 8/8 端到端验证，并以独立 S1、原规程 5 轮早停强 B1、等 S2 时间预算 B1 和 10,458 题零重叠独立确认集排除主要混杂因素。
2. **Uncovering the Discrimination–Generation Trade-Off and Resolving Apparent Long-Tail Degradation**：首次在参数化图推理中将自由生成拆解为“候选内混淆”与“候选外概率泄漏”，揭示对比微调在大幅提升闭集关系判别（包括长尾宏平均 `+24.44 pp` / `+23.32 pp`）的同时，因无约束解码下的似然偏移导致超过 70% 的候选外错答实际上“心中已选对、嘴上说偏了”，从而澄清表观长尾退化的真实根因。
3. **Controlled Falsification of Negative-Mining and Adaptive-Weighting Assumptions**：通过固定均值/打乱权重、教师分数置换和 Top-9 浓度对照，厘清“序列级对比目标本身”与“困难负例挖掘/逐题加权”的真实贡献边界，并给出不同关系池特征与计算预算下的实操选型指南。

### 5.3 逐节修改与图表升级清单

| 章节 / 图表 | 现有初稿状态 | 升级改造动作 |
| --- | --- | --- |
| **§1 Introduction** | 3 段平铺介绍，无张力、无贡献条目 | 改用“记住图 ≠ 分清关系”开篇；重写为“悖论 → 干预 → 核心反直觉发现 → 3 条 Contributions”结构；首屏引入 **Figure 1 动机图**（展示 B1 混淆 vs 对比训练闭集 91.7% 但自由生成输出 `Executive Producer` 少 `s` 的泄漏案例）。 |
| **§2 Related Work** | 仅覆盖 KG-BERT/KGT5/GRIP 和 RotatE/SimKGC/Qiao | 必补两条高分文献线：① **序列级候选对比问答先例**：Dua et al. (EMNLP 2021, *Learning with Instance Bundles for Reading Comprehension*, `2021.emnlp-main.584`)，明确说明损失形式渊源与本文在参数化图记忆与生成泄漏分析上的差异（直接解决 C001）；② **LLM 对比微调的似然偏移 / 概率泄漏**：Razin et al. (2024, *Unintentional Unalignment: Likelihood Displacement in DPO*, `arXiv:2410.08847`)、DPO-Shift (`arXiv:2502.07599`) 等，将本文的 OOV 概率泄漏锚定到主流 LLM 理论框架。 |
| **§3 Method** | 以“Soft-Mix”为中心叙述 | 改为先讲极简核心目标（S2 候选 InfoNCE + 零泄漏训练图过滤），再将均匀覆盖、教师混淆 Top-K、Soft-Mix 与实例加权 $\lambda_q$ 统一表述为四个待检验的设计维度（H1–H4）。 |
| **§4 Experiments** | 已有 8/8 主表与旧消融表 | 主表补全与原 GRIP 规程差异说明 + 补入 **强 B1（Llama WN `42.72%`）** 与 **已有补充种子**；新增 **Table 2（表 B：主测试集 + 10,458 独立确认集的 Greedy vs Closed-Set Micro/Macro 对照，若 P0 跑完则升级为完整 8/8 矩阵）**；消融表补入 **`teacher_shuffled` (`90.84%`) vs `Soft-Mix` (`90.36%`) vs `Top-9` (`92.14%`)**。 |
| **§5 Mechanistic Analysis** | 散落在 4.3/4.4 与 Discussion 中，且误判长尾退化 | 独立升格为核心章节：`§5.1` 误差状态转移与 OOV 真实错例分类；`§5.2` 判别—生成鸿沟与长尾“伪退化”反转（含确认集复现）；`§5.3` 负例浓度与加权迷信的受控证伪（负例池覆盖率 vs 教师质量）。 |
| **§6 Cost & Limitations** | 成本和局限写得很扎实 | 保留诚实度，新增 **免教师路线 vs 教师 Top-K 路线 vs 推理期闭集打分回收** 的实用帕累托建议；明确限定单 seed、1-hop 关系预测和有候选列表场景的结论边界。 |
| **Figure 1–4 升级** | 已有 4 张 PDF 图 | **Fig 1**：新增右侧“闭集排第 1 但自由生成 OOV 泄漏”的直观示例框；**Fig 3**：新增“Greedy Macro (−8.82 pp) vs Closed-Set Macro (+24.44 pp)”对比子图，替代原单一频次退化柱状图；**Fig 4**：在成本—精度图上补标 `teacher_shuffled`（免教师近似点）与 `Top-9 Hard`（高收益点）。 |

---

## 6. 10 天冲刺定稿排期与投稿对接

| 阶段 | 时间窗口 | 核心任务 | 交付验收 |
| --- | --- | --- | --- |
| **Stage 1：零重训闭集补全与统计归档** | Day 1–2 | 复用现存 14 个 adapter 跑完剩余 7 组纯推理 `closed_set` 候选打分 + 全 8 组统一 Relation-Macro EM 与 OOV 分类统计；将 11/27–12/01 的 5 项新产物同步摘要 JSON 到 Git `results/archive/` | 完整 8/8 `Greedy vs. Closed-Set` 汇总表与可复算脚本全部入库，数字 100% 机器对齐 |
| **Stage 2：中英文稿与图表重构** | Day 3–6 | 按第 5 节蓝图同步重写 `manuscript/GRIP-CU.tex`、`GRIP-CU_中文版.tex`（建议同步重命名主文档或保留兼容入口），更新 Fig 1–4 与 Related Work 引用（Dua 2021 + Likelihood Displacement 文献） | 中英文稿叙事完全围绕“四拍主线”，所有旧版未整合实验全部入表入图 |
| **Stage 3：数值、引用与复现包审计** | Day 7–8 | 逐数字核对摘要、正文、表格、图表与 JSON；核验匿名化与复现脚本；按 CCF-B 审稿标准做一次全稿模拟审稿（重点复查 C001–C004 是否全部闭环） | 0 数值不一致、0 孤立引用、模拟评审无高危硬伤 |
| **Stage 4：投稿定稿与磁盘释放** | Day 9–10 | 选定目标 CCF-B 会议（优先 **CIKM Full / ECML-PKDD Research / COLING / EMNLP**）并套用官方模板排版；清理服务器 9–10 月废弃中间 checkpoint，释放 `150+ GB` 空间供第二篇 `TG-Plan` P0 启动 | 形成可投稿 PDF + 复现材料包；服务器磁盘恢复安全余量 |

---

## 7. 与学位论文及第二篇 `TG-Plan` 的统一叙事衔接

完成本轮重构后，整篇学位论文（《面向政务智能体的知识图谱增强推理与工具依赖规划方法研究》）的第三章与第四章形成高度对称的统一理论脉络：

- **第三章（C-GRIP，本文）**：研究**知识侧**——参数内图推理中“词元似然合法 ≠ 关系决策边界正确”，通过序列级候选对比微调压缩关系混淆，并揭示/定量刻画无约束生成下的候选外概率泄漏（OOV Drift）及负例选择边界。
- **第四章（TG-Plan，第二篇）**：研究**行动/工具侧**——多工具协同执行中“单字段来源合法且 API 接受 ≠ 跨分支参数组合符合用户意图”，通过参数级依赖图检索与反事实执行验证困难负例的联合绑定，抑制静默错误写入（Binding Drift / Misalignment）。
- **两章共享核心方法论**：均以**“结构化约束 + 受控反事实/困难负例 + 端到端状态/判别解耦诊断”**破解大语言模型在复杂结构化推理中的局部似然错位问题。
