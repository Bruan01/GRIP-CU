# Llama本地B1优化字段核对

状态：已完成。

对FB、CoDEx-M、NELL的已保存B1与固定迁移SC-CL配置逐项核对MATCHED_FIELDS及输入/Stage1路径，结果见`11_paper/artifacts/review_followup_20261126/llama_b1_config_parity.json`。

```json
[
  {
    "dataset": "fb15k237_2",
    "differences": [
      {
        "field": "lambda_candidate",
        "B1": 0.0,
        "SC_CL_fixed": 0.11229873660012951
      }
    ],
    "same_recorded_inputs_and_Stage1": true,
    "same_recorded_optimization_except_loss": true,
    "scope": "fixed transfer SC-CL only; adaptive FB64 is different budget"
  },
  {
    "dataset": "codexm",
    "differences": [
      {
        "field": "lambda_candidate",
        "B1": 0.0,
        "SC_CL_fixed": 0.11229873660012951
      }
    ],
    "same_recorded_inputs_and_Stage1": true,
    "same_recorded_optimization_except_loss": true,
    "scope": "fixed transfer SC-CL only; adaptive FB64 is different budget"
  },
  {
    "dataset": "nell23k",
    "differences": [
      {
        "field": "lambda_candidate",
        "B1": 0.0,
        "SC_CL_fixed": 0.11229873660012951
      }
    ],
    "same_recorded_inputs_and_Stage1": true,
    "same_recorded_optimization_except_loss": true,
    "scope": "fixed transfer SC-CL only; adaptive FB64 is different budget"
  }
]
```

这项核对不等于性能评测完成，也不证明等FLOPs；FB自适应第64步不能与32步B1冒充等步数比较。
