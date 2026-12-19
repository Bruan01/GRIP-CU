# SC-CL 论文工作区

## 阅读与修改入口

- [当前论文 PDF](SC-CL_sota_paper.pdf)：以用户指定的 2026-11-09 版本为基准修订，并由下方 LaTeX 工程重新编译；提交前的原始版本保存在 [只读基线备份](artifacts/SC-CL_sota_paper_original_20261109.pdf)。
- [最新修订审查](review/SC-CL_sota_revision_audit_20261110.md)：逐页问题、实验遗漏、来源与可直接使用的替换文字。
- [可编辑 LaTeX 正文](main/main.tex)及[对应 PDF](main/main.pdf)：当前论文的可重建源文件；根目录 PDF 与这里的编译产物保持一致。2026-11-27依据补证任务恢复FB/NELL/WN的Full诱导逐题频率桶配额控制，主文及附录保留所有差异，并补充固定模型配对区间和已知正例重叠审计。
- [四数据集采样分布图](main/figures/sampling_distribution_seed2026/README.md)：六张实测分布图、JS距离与条件分布，含可编辑SVG与论文插入片段。
- [文献启发的采样诊断](main/figures/sampling_diagnostics_seed2026/README.md)：七页图表包，覆盖三个有已训练逐题对照的数据集的选择分布、联合富集、原始关系边际、FB成分对照及逐题差异；[调研依据](review/sampling_plot_literature_20261110.md)。
- [实验证据索引](artifacts/README.md)：按实验查找结果、逐题CSV和审计。
- [Gemini交接包](gemini_handoff/00_README.md)：2026-11-09静态快照；其WN“未完成”状态已过时，最新结果见证据索引和修订审查。

目标为二区期刊，具体期刊待选；ICLR 2026模板用于工作稿排版。

## 当前结果

论文研究固定实体对上的关系候选学习：结构画像与冻结B1反馈构建固定候选库，再区分候选身份与频率组成的影响。

三个主数据集的获选配置已完成直接解码评测。当前稿展示FB的Full、Uniform、两个单信号和独立全局训练边频次比例控制；排序表展示Full、Uniform及独立频次规则。NELL/WN各展示Full、Uniform与频率配额匹配随机。原始记录、宏平均、频率层级和全部带符号差异保留。CoDEx-M当前主模型仍缺完整重排和已训练Uniform控制；WN仍是历史候选池条件下的探索性证据，保留实体对核验和B1复现限制。

所有结果为单种子证据；当前稿保留Profile-only负结果、Full相对配额的近零/负差、低频退化、K非单调及历史NELL生成退化。独立指数1频次规则的负结果不排除其他频率解释，结构信号独立因果收益未建立。原图、原始数值与全部带符号比较仍留内部证据。CLEGR图级QA不纳入本文。

## 目录职责

| 路径 | 内容 |
|---|---|
| `main/` | 可编辑正文、章节、引用、结果表与TikZ机制图 |
| `main/figures/python_results_20261103/` | 可独立重建的实测图表包及来源CSV；固定历史数据快照 |
| `artifacts/` | 实验结果、逐题数据、来源审计、原始用户图稿与清理清单 |
| `review/` | 最新PDF修订审查、核验脚本和机器可读结果 |
| `gemini_handoff/` | 可携带的历史交接快照 |
| `template/iclr2026/` | 编译需要的样式、数学命令和参考文献样式 |
| 根目录规划文件 | `paper_outline.md`、`section_plan.md`、实验矩阵、`results_status.md`及`EXPERIMENT_ROADMAP.md`；包含历史时点，状态以实验结果和最新审查为准 |

2026-11-10已清理未使用图形方案、占位图、教学残留、构建缓存和表格预览。历史写作与审阅记录移至[历史档案](../12_ai_logs/paper_history/20261110/README.md)，移动文件保持原字节。删除路径、原始SHA256及Git恢复基点见[清理清单](artifacts/cleanup_20261110.json)。实测结果、正式正文、当前 PDF、原始 PDF 备份、原始用户 SVG/JPG 及实测图表包保留。

## 重建

在仓库根目录重建表格：

```bash
/home/kieran/miniconda3/envs/guardenv/bin/python 11_paper/main/tables/build_result_tables.py
```

编译仓库LaTeX版本：

```bash
cd 11_paper/main
BSTINPUTS=../template/iclr2026: latexmk -xelatex -bibtex -interaction=nonstopmode -halt-on-error -outdir=build main.tex
cp build/main.pdf main.pdf
cp build/main.pdf ../SC-CL_sota_paper.pdf
```

需要XeLaTeX和正文指定的中文字体。编译缓存位于`main/build/`，不进入Git。以上复制命令同时更新两处当前论文PDF，原始指定PDF备份不覆盖。旧表格来源清单`artifacts/table_sources.json`保留；本轮表格来源清单与验证记录另存`artifacts/manuscript_presentation_20261126/`。

2026-11-26的排除展示图包（现为历史版本）通过guardenv运行`11_paper/tools/build_manuscript_presentation_figures_20261126.py`导出，只使用已有CSV，不启动训练或推理。输出为`main/figures/sampling_diagnostics_paper_20261126/`及`sampling_distribution_paper_20261126/`；插入片段已更新路径。原始图包、旧数值及全部审计不覆盖。

重算本轮PDF审查所用的结果：

```bash
/home/kieran/miniconda3/envs/guardenv/bin/python 11_paper/review/audit_sota_evidence_20261110.py
```

该脚本只进行CPU核验，不启动训练或推理。

## 2026-11-27补证执行

运行与产物：`artifacts/review_followup_20261126/`；逐任务完成记录：仓库根目录`实验补充11.27/`。首批12个串行GPU阶段已启动，当前新性能结果只能以completed_slices为准，排队与部分预测不能写作完成结果。

当前稿已恢复原完整图包。主表生成器恢复配额行，并将本轮来源清单另存review_followup目录；新增配对区间与正例重叠表分别由`analyze_review_existing_20261126.py`及`audit_review_candidate_risk_20261126.py --tables-only`导出。
