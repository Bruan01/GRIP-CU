# FB同配置generation-only参数预检

状态：已完成。记录日期：2026-11-27。

已在guardenv下完成原冻结训练入口的CPU参数解析与数据解析：训练QA=12,136，候选资格QA=3,109。与Full参考的MATCHED_FIELDS逐项比较，仅lambda_candidate由0.11229873660012951改为0；没有非零逐题损失权重覆盖。

保持同一Stage1、Full QA和候选库、seed2026、LoRA24/48、学习率、权重衰减、Adam epsilon、微批1/累积512、32优化步及120步调度。保存路径和checkpoint保留数是操作性差异，不改变优化参数。

本项仅为已完成预检；新增训练目前排队，不能据此报告新EM或其他性能，也不表示完成等FLOPs对照。

产物：`11_paper/artifacts/review_followup_20261126/training_parameter_audit.json`及运行目录中的`training_parameter_audit.log`、`training_preflight.log`。
