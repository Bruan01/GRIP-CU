"""Render human-readable tables only from the checked machine-readable package."""

import csv
import math

LABELS = {"wn18rr": "WN18RR", "nell23k": "NELL23K", "codexm": "CoDEx-M", "fb15k237": "FB15k-237",
          "b1": "B1", "soft_mix_1": "Soft-Mix", "top_k_hard": "Top-9 Hard",
          "teacher_shuffled": "teacher_shuffled"}


def percent(x):
    return "待评" if x is None else f"{100*x:.2f}"


def probability(test):
    p, exponent = test["p_value"], test["log10_p_value"]
    if p >= 1e-4:
        return f"{p:.4g}"
    # Don't present a floating-point underflow as a zero p-value.
    power = math.floor(exponent)
    return f"{10 ** (exponent - power):.3f}e{power}"


def table(header, rows):
    return ["| " + " | ".join(header) + " |", "|" + "---|" * len(header),
            *["| " + " | ".join(map(str, row)) + " |" for row in rows], ""]


def save_csv(path, rows):
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def render(package, output):
    arms, tests = [], []
    summary = ["# Stage 1 · Greedy 与闭集候选打分", "",
               f"正式主比较已完成 {package['closed_pairs']}/8 组闭集配对，"
               f"含额外对照共 {package['closed_arms']}/18 个闭集模型。"
               "全部 Greedy 结果均已按官方答案抽取规则复核。", "",
               "表内准确率以百分数表示，差值单位为百分点。箭头从 B1 指向 Soft-Mix。"
               "“待评”不参与统计。分母为零时，回收比例无定义。", ""]
    for scope, heading in (("official", "正式测试集"), ("nell23k_full", "附表 · NELL23K 全量备查")):
        primary, audit, paired, within = [], [], [], []
        for label, group in package[scope].items():
            backbone, dataset = label.split("/")
            name = backbone + " / " + LABELS[dataset]
            models = group["arms"]
            base = dict(scope=scope, backbone=backbone, dataset=dataset, n=group["n"],
                        relations=group["n_test_relations"])
            def arrow(kind, metric):
                if any(kind not in models[a] for a in ("b1", "soft_mix_1")):
                    return "待评"
                return " → ".join(percent(models[a][kind][metric]) for a in ("b1", "soft_mix_1"))

            primary.append([name, group["n"], group["n_test_relations"],
                            *[arrow(k, v) for k in ("greedy", "candidate_top1")
                              for v in ("micro_accuracy", "relation_macro_accuracy")]])
            def add_pair(left, right, kind, result, dest):
                lo, hi = result["paired_bootstrap_95"]
                test = result["mcnemar_exact"]
                tests.append(dict(**base, left=left, right=right, metric=kind,
                                  gains=result["gains"], regressions=result["regressions"],
                                  delta=result["delta"], lower95=lo, upper95=hi,
                                  macro_delta=result["macro_delta"],
                                  p_scientific=probability(test), log10_p=test["log10_p_value"]))
                dest.append([name, (LABELS[left] + " → " + LABELS[right]) if left != right
                             else LABELS[left], kind, result["gains"], result["regressions"],
                             percent(result["delta"]), f"[{percent(lo)}, {percent(hi)}]",
                             probability(test), percent(result["macro_delta"])])

            for arm, item in models.items():
                g, c = item["greedy"], item.get("candidate_top1", {})
                cols = [g["micro_accuracy"], g["relation_macro_accuracy"],
                        c.get("micro_accuracy"), c.get("relation_macro_accuracy")]
                oov = item["official_counts"]["wrong_out_of_list"]
                hit = item.get("candidate_top1_correct_on_greedy_out_of_list")
                rate = item.get("oov_recovery_rate")
                recovery = "—" if not oov else ("待评" if hit is None else
                                                 f"{hit}/{oov} ({percent(rate)}%)")
                kinds = item["oov"]
                audit.append([name, LABELS[arm], *map(percent, cols), oov,
                              kinds["other_canonical_relation"], kinds["unmapped_answer_text"],
                              kinds["no_official_answer"], recovery])
                rank = item.get("exact_label_rank", {})
                arms.append(dict(**base, arm=arm, greedy_micro=cols[0], greedy_macro=cols[1],
                                 closed_micro=cols[2], closed_macro=cols[3], **item["official_counts"],
                                 **kinds, recovered=hit, recovery_rate=rate,
                                 ties_at_top=item.get("ties_at_top"), mrr=rank.get("mrr"),
                                 hits_at_3=rank.get("hits@3")))
                if c:
                    add_pair(arm, arm, "Greedy → 闭集", item["greedy_to_closed"], within)
            for contrast, effects in group["comparisons"].items():
                left, right = contrast.split("_to_")
                for kind in ("greedy", "candidate_top1"):
                    if kind in effects:
                        add_pair(left, right, kind, effects[kind], paired)
        summary += ["## " + heading, ""]
        summary += table(["骨干 / 数据集", "题数", "关系数", "Greedy Micro", "Greedy Macro",
                          "闭集 Micro", "闭集 Macro"], primary)
        summary += ["### 各模型与 Greedy 候选外错答", ""]
        summary += table(["骨干 / 数据集", "模型", "Greedy Micro", "Greedy Macro", "闭集 Micro",
                          "闭集 Macro", "OOV", "其他规范关系", "未映射文本", "空抽取",
                          "OOV 中闭集答对"], audit)
        for title, rows in (("同一解码方式下的模型配对", paired), ("同一权重下的解码配对", within)):
            if rows:
                summary += ["### " + title, ""]
                summary += table(["骨干 / 数据集", "模型", "指标", "错→对", "对→错", "Δ Micro",
                                  "Micro 95% CI", "双侧 p", "Δ Macro"], rows)
    summary += ["## 统计口径", "",
                "- 正式 NELL23K 使用 aligned 数据，排除 nell23k:test:4943。全量附表单独复算，不合并计数。",
                "- Relation-Macro EM 等权平均测试集中各原始关系的正确率。NELL23K 用原始三元组核对关系 ID。",
                "- 闭集按候选续写的逐词元平均对数概率排序。同分取题面中靠前者，Top-1 按官方归一化规则判分。",
                "- OOV 指 Greedy 错答且官方抽取结果不在该题候选中。三类互斥。回收率以每个模型自己的 OOV 为分母。",
                "- 每项 Micro 差值按题目配对，bootstrap 10,000 次，种子 2026。双侧精确 McNemar 检验未作多重比较校正。",
                "- Macro 差值为描述性统计。单个训练种子的题目级区间不反映跨种子波动。", ""]
    (output / "REPORT.md").write_text("\n".join(summary))
    save_csv(output / "models.csv", arms)
    save_csv(output / "paired.csv", tests)
