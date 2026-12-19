# 论文展示修订与检查记录

完成日期：2026-11-26。本轮只改变论文展示，不启动训练或模型推理。

## 修改

- `main/main.tex`及`main/sections/{introduction,experiments,analysis,discussion,conclusion,appendix}.tex`：删除Qwen FB/NELL/WN Full诱导逐题频率桶配额随机对照的结果、协议和解释；改用剩余已有比较，保留单种子、Full获选配置、开发测试暴露和频率未排除等限制。
- `main/sections/method.tex`：只替换一段中的后续实验指向；数学内容及其余方法文本与修订前逐字一致。
- `main/tables/build_result_tables.py`与7张受影响结果表：默认论文展示筛选，防止重建恢复排除行；其余3张主结果/K/文献表保持原字节。原`artifacts/table_sources.json`不覆盖，本轮另存来源清单。
- 4个图插入TeX片段：同步图注及图片路径。两套`*_paper_20261126`展示图从原冻结CSV重新导出，原图、原始脚本和数据保留。主文子图编号经目视检查修正。
- 实验矩阵JSON仅追加`manuscript_presentation`与`paper_display`字段，原状态/结果/证据字段完整相等；Markdown、提纲、章节计划、证据索引和README同步当前展示，原历史记录保留。
- `SC-CL_sota_paper.pdf`与`main/main.pdf`同步为同一22页编译产物。全部修改/新增文件详见`changed_files.json`。

## 检查

1. `protected_before.json`中的280个结果、审计、源代码、原图和公式文件SHA全部不变；修订前PDF另存`manuscript_before.pdf`。
2. 可达26个TeX输入、53个label、57处交叉引用和18个文献键核验；11个嵌入图文件存在且不含排除系列。
3. 当前正文/附录TeX及最终PDF均无该对照名称与其专属已展示分数；独立全局训练边频次比例规则的EM70.57/H@1 87.01及其局限保留。
4. XeLaTeX/BibTeX编译成功，零未定义引用/引文、零溢出框、零缺字。现有CJK小型大写回退及1处Underfull vbox提醒保留，经实际渲染未见缺字、重叠或裁切。
5. 查看全部22页PDF的6张联系表；小修后再次查看第7/20页，其他20页最终像素与已检查版一致。13组图的画布越界文字均为空。
6. 新增或受影响的7张表行数、来源与数值核验；三张未受影响表及旧来源清单原字节不变。完整机器记录见`validation.json`、渲染记录见`render_review.json`。

## 结论范围与后续

移除展示不改变科学证据，也不会证明频率解释已被排除或结构具有独立因果收益。保留Profile负结果、K非单调、低频绝对表现不足、历史NELL生成退化及WN核验/B1复现限制。

只建议、不执行：优先严格同配置generation-only；其次CoDEx-M Full完整排名和固定配置Uniform-9；再补冻结配置后的多种子，并进行CPU风险审计及WN协议核验。细节见`FOLLOWUP_EXPERIMENTS.md`。不新增此前已取消的Llama B1复线。
