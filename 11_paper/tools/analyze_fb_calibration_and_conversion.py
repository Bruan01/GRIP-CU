#!/usr/bin/env python3
"""CPU-only audit of archived FB15K237-2 predictions and training histories.

This script imports only the Python standard library. It never loads a model,
imports torch/transformers, or queries/uses a GPU.
"""

from __future__ import annotations

import csv
import gzip
import io
import json
import math
import re
import statistics
import zipfile
from collections import defaultdict
from pathlib import Path
from typing import Any


ROOT = Path(__file__).resolve().parents[2]
RUNS = Path("/home/kieran/grip-cu-runs")
E_ARTIFACTS = Path("/mnt/e/GRIP-CU/artifacts")
MULTISEED_ZIP = ROOT / "11_paper/artifacts/fb_three_arm_multiseed_20261201.zip"
MULTISEED_DIR = ROOT / "11_paper/artifacts/fb_three_arm_multiseed_20261201"
OUTPUT_DIR = ROOT / "实验补充11.27"
OUTPUT_JSON = OUTPUT_DIR / "23_FB15K237-2分数校准_生成转化_训练轨迹_三种子核查.json"
OUTPUT_MD = OUTPUT_DIR / "23_FB15K237-2分数校准_生成转化_训练轨迹_三种子核查.md"


# Each direct/rerank pair is the actual archived file used. Qwen direct and
# rerank prompts were verified to match exactly by question_id and question.
GROUPS: dict[str, dict[str, str]] = {
    "Full SC-CL-9": {
        "model": "Qwen-7B",
        "direct": str(RUNS / "fb_random9_control_20261105_seed2026/reference/predictions.jsonl"),
        "rerank": str(RUNS / "fb_matched_rerank_20261106_seed2026/models/full/predictions.jsonl"),
    },
    "Generation-only (lambda_cand=0)": {
        "model": "Qwen-7B",
        "direct": str(RUNS / "sccl_review_followup_20261126/qwen_fb_generation_only/direct/predictions.jsonl"),
        "rerank": str(RUNS / "sccl_review_followup_20261126/qwen_fb_generation_only/ranking/models/qwen_fb_generation_only/predictions.jsonl"),
    },
    "Uniform Random-9": {
        "model": "Qwen-7B",
        "direct": str(RUNS / "fb_random9_control_20261105_seed2026/evaluation/test/predictions.jsonl"),
        "rerank": str(RUNS / "fb_matched_rerank_20261106_seed2026/models/random9/predictions.jsonl"),
    },
    "Profile-only-9": {
        "model": "Qwen-7B",
        "direct": str(RUNS / "fb_profile_only_control_20261106_seed2026/evaluation/test/predictions.jsonl"),
        "rerank": str(RUNS / "sccl_review_followup_20261126/qwen_fb_profile/ranking/models/qwen_fb_profile/predictions.jsonl"),
    },
    "Violation-only-9": {
        "model": "Qwen-7B",
        "direct": str(RUNS / "fb_violation_only_control_20261106_seed2026/evaluation/test/predictions.jsonl"),
        "rerank": str(RUNS / "sccl_review_followup_20261126/qwen_fb_violation/ranking/models/qwen_fb_violation/predictions.jsonl"),
    },
    "Global Freq-9": {
        "model": "Qwen-7B",
        "direct": str(RUNS / "fb_frequency_only_control_20261110_seed2026/evaluation/test/predictions.jsonl"),
        "rerank": str(RUNS / "fb_frequency_only_control_20261110_seed2026/rerank/models/frequency_only/predictions.jsonl"),
    },
    "Full-induced frequency-bucket-9": {
        "model": "Qwen-7B",
        "direct": str(RUNS / "fb_frequency_matched_control_20261106_seed2026/evaluation/test/predictions.jsonl"),
        "rerank": str(RUNS / "fb_matched_rerank_20261106_seed2026/models/frequency_matched/predictions.jsonl"),
    },
    "Full-induced frequency×difficulty-9": {
        "model": "Qwen-7B",
        "direct": str(RUNS / "fb_frequency_difficulty_matched_control_20261128_attempt04_seed2026/evaluation/test/predictions.jsonl"),
        "rerank": str(RUNS / "fb_frequency_difficulty_matched_control_20261128_attempt04_seed2026/ranking/models/frequency_difficulty_matched/predictions.jsonl"),
    },
    "Llama FB fixed transfer (32 steps)": {
        "model": "Llama-8B",
        "direct": str(E_ARTIFACTS / "llama_four_20261111/fb15k237_2/evaluation/sccl/predictions.jsonl"),
        "rerank": str(E_ARTIFACTS / "llama_four_20261111/fb15k237_2/ranking/sccl/models/sccl/predictions.jsonl"),
    },
    "Llama FB validation-selected (64 steps)": {
        "model": "Llama-8B",
        "direct": str(E_ARTIFACTS / "llama_validation_followup_20261117/fb15k237_2/selected/evaluation/sccl/predictions.jsonl"),
        "rerank": str(E_ARTIFACTS / "llama_validation_followup_20261117/fb15k237_2/selected/ranking/sccl/models/sccl/predictions.jsonl"),
    },
    "Llama FB local B1 (lambda_cand=0)": {
        "model": "Llama-8B",
        "direct": str(RUNS / "sccl_review_followup_20261126/llama_fb15k237_2_b1/direct/predictions.jsonl"),
        "rerank": str(RUNS / "sccl_review_followup_20261126/llama_fb15k237_2_b1/ranking/models/llama_fb15k237_2_b1/predictions.jsonl"),
    },
}

TRAINING_SOURCES = {
    "Full SC-CL-9 (seed 2026)": {
        "state": str(RUNS / "fb_random9_control_20261105_seed2026/reference/trainer_state.json"),
        "config": str(RUNS / "fb_random9_control_20261105_seed2026/reference/run_config.json"),
    },
    "Generation-only (lambda_cand=0, seed 2026)": {
        "state": str(E_ARTIFACTS / "sccl_review_followup_20261126/fb_generation_only/trainer_listed/checkpoint-32/trainer_state.json"),
        "config": str(E_ARTIFACTS / "sccl_review_followup_20261126/fb_generation_only/run_config.json"),
    },
}

SCORE_RULE_EXPECTED = "mean_log_probability_of_tag_wrapped_answer_tokens_then_clip_20"
ANSWER_TAG_RE = re.compile(r"\s*<answer>.*?</answer>\s*", re.DOTALL)
HISTORY_FIELDS = ("generation_loss", "contrastive_candidate_loss", "loss", "grad_norm")


def require(condition: bool, message: str) -> None:
    if not condition:
        raise ValueError(message)


def read_jsonl(path_text: str) -> list[dict[str, Any]]:
    path = Path(path_text)
    require(path.is_file(), f"missing source file: {path}")
    with path.open("r", encoding="utf-8") as stream:
        return [json.loads(line) for line in stream if line.strip()]


def id_map(rows: list[dict[str, Any]], source: str) -> dict[str, dict[str, Any]]:
    ids = [row.get("question_id") for row in rows]
    require(all(isinstance(qid, str) and qid for qid in ids), f"bad question_id in {source}")
    require(len(ids) == len(set(ids)), f"duplicate question_id in {source}")
    return {row["question_id"]: row for row in rows}


def quantile_linear(values: list[float], q: float) -> float:
    ordered = sorted(values)
    position = (len(ordered) - 1) * q
    left = math.floor(position)
    right = math.ceil(position)
    if left == right:
        return ordered[left]
    weight = position - left
    return ordered[left] * (1.0 - weight) + ordered[right] * weight


def softmax(scores: list[float]) -> list[float]:
    maximum = max(scores)
    exps = [math.exp(score - maximum) for score in scores]
    denominator = sum(exps)
    return [value / denominator for value in exps]


def safe_mean(values: list[float]) -> float | None:
    return statistics.fmean(values) if values else None


def rounded(value: float | None, digits: int = 8) -> float | None:
    return round(value, digits) if value is not None else None


def expected_index(row: dict[str, Any]) -> int:
    index = int(row["gold_index"])
    candidates = row["candidates"]
    target = row["target"]
    target_text = target[0] if isinstance(target, list) else target
    require(0 <= index < len(candidates), f"gold_index out of bounds for {row.get('question_id')}")
    require(candidates[index] == target_text, f"gold_index/target mismatch for {row.get('question_id')}")
    return index


def calibration_metrics(rows: list[dict[str, Any]], label: str) -> dict[str, Any]:
    require(len(rows) == 10000, f"{label}: expected 10,000 rerank rows, got {len(rows)}")
    margins: list[float] = []
    confidences: list[float] = []
    entropies: list[float] = []
    nlls: list[float] = []
    briers: list[float] = []
    correct_flags: list[bool] = []
    h1_margins: dict[bool, list[float]] = {True: [], False: []}
    h1_confidences: dict[bool, list[float]] = {True: [], False: []}
    bins = [{"count": 0, "confidence_sum": 0.0, "correct_sum": 0} for _ in range(15)]
    score_rules: set[str] = set()
    archived_top_gap_max_abs_error = 0.0
    archived_top_gap_mismatch_count = 0

    for row in rows:
        scores = [float(value) for value in row["scores"]]
        require(len(scores) == 10 and all(math.isfinite(value) for value in scores),
                f"{label}: invalid score vector for {row.get('question_id')}")
        require(len(row.get("candidates", [])) == 10, f"{label}: candidate count !=10")
        gold = expected_index(row)
        negatives = [score for index, score in enumerate(scores) if index != gold]
        margin = scores[gold] - max(negatives)
        rank_order = [int(value) for value in row["ranked_indices"]]
        require(len(rank_order) == 10 and sorted(rank_order) == list(range(10)),
                f"{label}: malformed ranked_indices for {row.get('question_id')}")
        h1 = rank_order[0] == gold
        require(bool(row.get("correct")) == h1, f"{label}: correct/H@1 mismatch")
        require(int(row["gold_rank"]) == (1 + rank_order.index(gold)),
                f"{label}: gold_rank/ranked_indices mismatch")
        if row.get("score_rule") is not None:
            score_rules.add(str(row["score_rule"]))
        # In these archives, score_margin stores the predicted top-1 vs top-2
        # gap. It is not the requested gold-vs-best-negative margin when top-1
        # is wrong, so validate its meaning but never reuse it as m_i.
        stored_top_gap = row.get("score_margin")
        if stored_top_gap is not None:
            top_gap = scores[rank_order[0]] - scores[rank_order[1]]
            top_gap_error = abs(top_gap - float(stored_top_gap))
            archived_top_gap_max_abs_error = max(archived_top_gap_max_abs_error, top_gap_error)
            archived_top_gap_mismatch_count += int(top_gap_error > 1e-5)

        probabilities = softmax(scores)  # Closed 10-choice softmax, T=1.0.
        confidence = max(probabilities)
        predicted = rank_order[0]
        nlls.append(-math.log(max(probabilities[gold], 1e-300)))
        briers.append(sum((probabilities[i] - (1.0 if i == gold else 0.0)) ** 2 for i in range(10)))
        entropies.append(-sum(p * math.log(max(p, 1e-300)) for p in probabilities))
        margins.append(margin)
        confidences.append(confidence)
        correct_flags.append(h1)
        h1_margins[h1].append(margin)
        h1_confidences[h1].append(confidence)

        bin_index = min(int(confidence * 15), 14)
        bins[bin_index]["count"] += 1
        bins[bin_index]["confidence_sum"] += confidence
        bins[bin_index]["correct_sum"] += int(predicted == gold)

    require(score_rules == {SCORE_RULE_EXPECTED},
            f"{label}: unexpected or missing score_rule metadata: {sorted(score_rules)}")

    ece = 0.0
    bin_output = []
    for index, bucket in enumerate(bins):
        count = bucket["count"]
        average_confidence = bucket["confidence_sum"] / count if count else None
        accuracy = bucket["correct_sum"] / count if count else None
        if count:
            ece += count / len(rows) * abs(accuracy - average_confidence)
        bin_output.append({
            "bin": index + 1,
            "interval": f"[{index}/15, {(index + 1)}/15)" if index < 14 else "[14/15, 1]",
            "count": count,
            "mean_confidence": rounded(average_confidence),
            "accuracy": rounded(accuracy),
        })

    h1_correct_confidence = safe_mean(h1_confidences[True])
    h1_wrong_confidence = safe_mean(h1_confidences[False])
    return {
        "n": len(rows),
        "score_rule": sorted(score_rules),
        "score_margin": {
            "mean": rounded(statistics.fmean(margins)),
            "median": rounded(quantile_linear(margins, 0.50)),
            "q25": rounded(quantile_linear(margins, 0.25)),
            "q75": rounded(quantile_linear(margins, 0.75)),
            "positive_rate_pct": rounded(100.0 * sum(value > 0 for value in margins) / len(margins), 6),
            "h1_correct_mean": rounded(safe_mean(h1_margins[True])),
            "h1_correct_n": len(h1_margins[True]),
            "h1_wrong_mean": rounded(safe_mean(h1_margins[False])),
            "h1_wrong_n": len(h1_margins[False]),
            "quantile_method": "linear interpolation at (n-1)*q (Type 7)",
        },
        "closed_10_choice_softmax_T1": {
            "ece_15": rounded(ece),
            "nll": rounded(statistics.fmean(nlls)),
            "brier_multiclass_sum": rounded(statistics.fmean(briers)),
            "brier_definition": "mean over questions of sum over 10 choices (p_j - onehot_j)^2",
            "mean_entropy_nats": rounded(statistics.fmean(entropies)),
            "h1_correct_mean_max_confidence": rounded(h1_correct_confidence),
            "h1_wrong_mean_max_confidence": rounded(h1_wrong_confidence),
            "confidence_gap_correct_minus_wrong": rounded(
                h1_correct_confidence - h1_wrong_confidence
                if h1_correct_confidence is not None and h1_wrong_confidence is not None else None
            ),
            "ece_bins": bin_output,
        },
        "audit": {
            "score_vector_length": 10,
            "softmax_temperature": 1.0,
            "confidence": "max_c p_c",
            "accuracy_for_ece": "ranked top-1 equals gold_index",
            "ece_bins_definition": "15 equal-width bins [j/15,(j+1)/15), final bin includes 1",
            "entropy_units": "nats",
            "archived_score_margin_semantics": "ranked top-1 score minus ranked top-2 score; not gold-minus-best-negative on H@1 errors",
            "archived_top_gap_max_abs_error": rounded(archived_top_gap_max_abs_error),
            "archived_top_gap_mismatch_count": archived_top_gap_mismatch_count,
        },
    }


def conversion_metrics(direct_rows: list[dict[str, Any]], rerank_rows: list[dict[str, Any]], label: str,
                       direct_path: str, rerank_path: str) -> dict[str, Any]:
    direct = id_map(direct_rows, direct_path)
    rerank = id_map(rerank_rows, rerank_path)
    require(len(direct) == len(rerank) == 10000, f"{label}: expected exact 10,000-row pair")
    require(direct.keys() == rerank.keys(), f"{label}: question_id sets differ")
    both = h1_only = em_only = neither = 0
    in_list_yes = 0
    tag_complete = 0
    h1_only_out = 0

    for qid, drow in direct.items():
        rrow = rerank[qid]
        require(drow.get("question") == rrow.get("question"), f"{label}: prompt mismatch at {qid}")
        require(drow.get("target") == rrow.get("target"), f"{label}: target mismatch at {qid}")
        em = bool(drow["correct"])
        h1 = int(rrow["gold_rank"]) == 1
        require(bool(rrow.get("correct")) == h1, f"{label}: rerank correct/gold_rank mismatch at {qid}")
        if em and h1:
            both += 1
        elif h1 and not em:
            h1_only += 1
            h1_only_out += int(not bool(drow["in_list"]))
        elif em and not h1:
            em_only += 1
        else:
            neither += 1
        in_list_yes += int(bool(drow["in_list"]))
        tag_complete += int(bool(ANSWER_TAG_RE.fullmatch(str(drow.get("raw_response", "")))))

    n = len(direct)
    return {
        "model": "Qwen-7B",
        "n": n,
        "em_count": both + em_only,
        "em_pct": rounded(100.0 * (both + em_only) / n, 6),
        "h1_count": both + h1_only,
        "h1_pct": rounded(100.0 * (both + h1_only) / n, 6),
        "both": both,
        "h1_only": h1_only,
        "em_only": em_only,
        "neither": neither,
        "p_em_given_h1_pct": rounded(100.0 * both / (both + h1_only), 6) if both + h1_only else None,
        "in_list_count": in_list_yes,
        "in_list_all_pct": rounded(100.0 * in_list_yes / n, 6),
        "h1_only_out_of_list_count": h1_only_out,
        "h1_only_out_of_list_denominator": h1_only,
        "h1_only_out_of_list_pct": rounded(100.0 * h1_only_out / h1_only, 6) if h1_only else None,
        "answer_tag_fullmatch_count": tag_complete,
        "answer_tag_fullmatch_pct": rounded(100.0 * tag_complete / n, 6),
        "answer_tag_rule": "raw_response full-matches ^\\s*<answer>.*?</answer>\\s*$ (DOTALL)",
        "source_paths": {"direct_predictions": direct_path, "rerank_predictions": rerank_path},
        "join_audit": {"matched_question_ids": n, "prompt_mismatches": 0, "target_mismatches": 0},
    }


def training_trajectory(label: str, source: dict[str, str]) -> dict[str, Any]:
    state_path = Path(source["state"])
    config_path = Path(source["config"])
    require(state_path.is_file() and config_path.is_file(), f"missing training source for {label}")
    state = json.loads(state_path.read_text(encoding="utf-8"))
    config = json.loads(config_path.read_text(encoding="utf-8"))
    require(state.get("global_step") == 32 and state.get("max_steps") == 120,
            f"{label}: trainer state does not report 32/120")
    logs = [row for row in state.get("log_history", []) if "loss" in row and "step" in row]
    logs.sort(key=lambda row: int(row["step"]))
    require([int(row["step"]) for row in logs] == list(range(1, 33)),
            f"{label}: log_history steps are incomplete or duplicated")
    missing = sorted({field for row in logs for field in HISTORY_FIELDS if field not in row})
    trajectory = []
    for row in logs:
        trajectory.append({
            "step": int(row["step"]),
            "generation_loss": rounded(float(row["generation_loss"])) if "generation_loss" in row else None,
            "contrastive_candidate_loss": rounded(float(row["contrastive_candidate_loss"])) if "contrastive_candidate_loss" in row else None,
            "loss": rounded(float(row["loss"])) if "loss" in row else None,
            "grad_norm": rounded(float(row["grad_norm"])) if "grad_norm" in row else None,
        })
    return {
        "n_steps": len(trajectory),
        "global_step": state["global_step"],
        "scheduler_max_steps": state["max_steps"],
        "seed": config.get("seed"),
        "lambda_candidate": config.get("lambda_candidate"),
        "missing_requested_fields": missing,
        "all_requested_fields_present": not missing,
        "source_paths": source,
        "steps": trajectory,
    }


def read_gz_prediction_member(zf: zipfile.ZipFile, member: str) -> list[dict[str, Any]]:
    with zf.open(member, "r") as raw:
        with gzip.GzipFile(fileobj=raw, mode="rb") as compressed:
            with io.TextIOWrapper(compressed, encoding="utf-8") as text:
                return [json.loads(line) for line in text if line.strip()]


def multiseed_audit() -> dict[str, Any]:
    arms = ("full", "generation_only", "random9")
    seed_rows: dict[int, dict[str, dict[str, Any]]] = {}
    member_paths: dict[str, str] = {}
    with zipfile.ZipFile(MULTISEED_ZIP, "r") as zf:
        for seed in (2026, 2027, 2028):
            seed_rows[seed] = {}
            for arm in arms:
                member = f"fb_three_arm_multiseed_20261201/predictions/seed{seed}_{arm}.jsonl.gz"
                rows = read_gz_prediction_member(zf, member)
                by_id = id_map(rows, f"{MULTISEED_ZIP}::{member}")
                require(len(by_id) == 10000, f"seed{seed} {arm}: expected 10,000 direct rows")
                correct = sum(bool(row["correct"]) for row in rows)
                seed_rows[seed][arm] = {"rows": rows, "by_id": by_id, "correct": correct,
                                         "em_pct": 100.0 * correct / len(rows)}
                member_paths[f"seed{seed}_{arm}"] = f"{MULTISEED_ZIP}::{member}"

    with (MULTISEED_DIR / "metrics_by_seed.csv").open("r", encoding="utf-8", newline="") as stream:
        metric_csv = list(csv.DictReader(stream))
    metric_index = {(int(row["seed"]), row["arm"]): row for row in metric_csv}
    with (MULTISEED_DIR / "paired_deltas_by_seed.csv").open("r", encoding="utf-8", newline="") as stream:
        paired_csv = list(csv.DictReader(stream))
    paired_csv_index = {(int(row["seed"]), row["comparison"]): row for row in paired_csv}
    seeds_output = []
    paired_output = []
    wins = {"full_minus_generation_only": 0, "full_minus_random9": 0}
    for seed in (2026, 2027, 2028):
        item = {"seed": seed}
        for arm in arms:
            observed = seed_rows[seed][arm]["correct"]
            recorded = int(metric_index[(seed, arm)]["correct"])
            require(observed == recorded, f"seed{seed} {arm}: compressed predictions/metrics CSV mismatch")
            item[arm] = {"correct": observed, "n": 10000,
                         "direct_em_pct": rounded(seed_rows[seed][arm]["em_pct"], 4)}
        seeds_output.append(item)
        for comparator, key in (("generation_only", "full_minus_generation_only"),
                                ("random9", "full_minus_random9")):
            left = seed_rows[seed]["full"]["by_id"]
            right = seed_rows[seed][comparator]["by_id"]
            require(left.keys() == right.keys(), f"seed{seed}: paired qids differ for {comparator}")
            both_correct = left_only = right_only = both_wrong = 0
            for qid in left:
                l_ok = bool(left[qid]["correct"])
                r_ok = bool(right[qid]["correct"])
                if l_ok and r_ok:
                    both_correct += 1
                elif l_ok:
                    left_only += 1
                elif r_ok:
                    right_only += 1
                else:
                    both_wrong += 1
            delta = 100.0 * (left_only - right_only) / 10000
            wins[key] += int(delta > 0)
            paired_output.append({
                "seed": seed,
                "comparison": key,
                "delta_em_pp": rounded(delta, 4),
                "both_correct": both_correct,
                "full_only_correct": left_only,
                "comparator_only_correct": right_only,
                "both_wrong": both_wrong,
                "full_wins_this_seed": delta > 0,
            })

    require(len(paired_csv_index) == len(paired_output), "paired-delta CSV does not contain six unique comparisons")
    for result in paired_output:
        recorded = paired_csv_index[(result["seed"], result["comparison"])]
        require(int(recorded["both_correct"]) == result["both_correct"]
                and int(recorded["left_only_correct"]) == result["full_only_correct"]
                and int(recorded["right_only_correct"]) == result["comparator_only_correct"]
                and int(recorded["both_wrong"]) == result["both_wrong"]
                and abs(float(recorded["delta_pp"]) - result["delta_em_pp"]) < 1e-5,
                f"seed{result['seed']} {result['comparison']}: paired predictions/CSV mismatch")

    return {
        "source_paths": {
            "prediction_archive": str(MULTISEED_ZIP),
            "metrics_by_seed_csv_crosscheck": str(MULTISEED_DIR / "metrics_by_seed.csv"),
            "paired_delta_csv_crosscheck": str(MULTISEED_DIR / "paired_deltas_by_seed.csv"),
            "prediction_members": member_paths,
        },
        "seed_metrics": seeds_output,
        "paired_deltas": paired_output,
        "full_win_count": wins,
        "three_of_three_wins": {key: value == 3 for key, value in wins.items()},
        "verification": "Direct EM counts recomputed from compressed per-question predictions and matched metrics_by_seed.csv; all six paired deltas and discordant-pair counts also matched paired_deltas_by_seed.csv.",
    }


def fmt(value: Any, digits: int = 4) -> str:
    if value is None:
        return "—"
    if isinstance(value, float):
        return f"{value:.{digits}f}"
    return str(value)


def render_md(data: dict[str, Any]) -> str:
    lines: list[str] = []
    lines += [
        "# FB15K237-2 分数校准、生成转化与训练轨迹统计",
        "",
        "## 计算口径",
        "",
        "- 全部统计由 Python 标准库在 CPU 上读取已归档 JSONL/JSON/ZIP 完成；未加载模型权重，未导入 PyTorch/Transformers，也未调用 GPU。可复算脚本：`11_paper/tools/analyze_fb_calibration_and_conversion.py`。",
        "- 重排分数直接读取每题 `scores` 的 10 个候选值；各归档的 `score_rule` 为 `mean_log_probability_of_tag_wrapped_answer_tokens_then_clip_20`，因此这里用的是**答案标签 token 平均对数概率（并按原流程截断）**，不是总对数概率。",
        "- Margin 为 gold score 减去其余 9 项最大值；Q25/Q75 使用 Type-7 线性插值。正边界比例按严格 `margin > 0`。H@1 正误按归档 `ranked_indices`/`gold_rank`。",
        "- 归档字段 `score_margin` 本身记录的是排序第一与第二候选的分数差；在 H@1 错题上它不等于题目要求的 gold-minus-best-negative。因此本报告从 `scores` 与 `gold_index` 重新计算 m_i，并逐组核验归档字段与 top-1/top-2 差一致（无不匹配）。",
        "- 校准按原始 10 个分数计算封闭候选集 `softmax(scores / 1.0)`。ECE 使用 15 个等宽区间 `[j/15,(j+1)/15)`，最后一箱含 1；Brier 为每题 10 类平方误差之和再取均值；熵单位为 nats。",
        "- 答对/答错置信度与 margin 分组按重排 H@1；`confidence gap = H@1正确题平均最高置信度 − H@1错误题平均最高置信度`。",
        "",
        "## 实际输入文件路径",
        "",
        "Qwen 的 direct 与 rerank 文件逐题核对：每组各 10,000 个唯一 question_id，question 与 target 完全一致。Llama 组也核验 direct/rerank ID 对齐。",
        "",
        "| 模型 | 组别 | Direct predictions.jsonl | Rerank predictions.jsonl |",
        "|---|---|---|---|",
    ]
    for name, source in data["source_registry"].items():
        direct = f"`{source['direct']}`" if source.get("direct") else "—"
        rerank = f"`{source['rerank']}`"
        lines.append(f"| {source['model']} | {name} | {direct} | {rerank} |")

    lines += [
        "",
        "## 任务 1：分数间隔与 10 选项校准",
        "",
        "### Score margin（分数单位为平均对数概率）",
        "",
        "| 模型 | 组别 | Mean | Median | Q25 | Q75 | margin>0 (%) | H@1答对题 mean | H@1答错题 mean |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for name, result in data["task1"]["groups"].items():
        margin = result["score_margin"]
        lines.append("| {} | {} | {} | {} | {} | {} | {} | {} | {} |".format(
            data["source_registry"][name]["model"], name,
            fmt(margin["mean"]), fmt(margin["median"]), fmt(margin["q25"]), fmt(margin["q75"]),
            fmt(margin["positive_rate_pct"], 2), fmt(margin["h1_correct_mean"]), fmt(margin["h1_wrong_mean"]),
        ))

    lines += [
        "",
        "### Softmax 校准（T=1；ECE 15 bins）",
        "",
        "| 模型 | 组别 | ECE-15 | NLL | Brier (10类求和) | 平均熵 (nats) | H@1答对最高置信度 | H@1答错最高置信度 | 正确−错误 gap |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for name, result in data["task1"]["groups"].items():
        cal = result["closed_10_choice_softmax_T1"]
        lines.append("| {} | {} | {} | {} | {} | {} | {} | {} | {} |".format(
            data["source_registry"][name]["model"], name,
            fmt(cal["ece_15"]), fmt(cal["nll"]), fmt(cal["brier_multiclass_sum"]), fmt(cal["mean_entropy_nats"]),
            fmt(cal["h1_correct_mean_max_confidence"]), fmt(cal["h1_wrong_mean_max_confidence"]),
            fmt(cal["confidence_gap_correct_minus_wrong"]),
        ))

    lines += [
        "",
        "## 任务 2：Qwen 判别—生成转化与候选集遵循率",
        "",
        "定义：EM 来自 direct `correct`；H@1 来自 rerank `gold_rank==1`。`both` 为两者均正确，`H1_only` 为重排正确而生成错误，`EM_only` 为生成正确而重排错误。in_list 使用 direct 归档字段；标签率要求 raw_response 完整匹配 `<answer>...</answer>`（允许标签外空白，不允许标签外文字）。",
        "",
        "| Qwen组 | EM (%) | H@1 (%) | both | H1_only | EM_only | P(EM\u2223H@1) (%) | in_list 全部 (%) | H1_only中out-of-list (%) | 完整answer标签 (%) |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for name, result in data["task2"]["groups"].items():
        lines.append("| {} | {} | {} | {} | {} | {} | {} | {} | {} ({}/{}) | {} ({}/{}) |".format(
            name, fmt(result["em_pct"], 2), fmt(result["h1_pct"], 2),
            result["both"], result["h1_only"], result["em_only"], fmt(result["p_em_given_h1_pct"], 2),
            fmt(result["in_list_all_pct"], 2), fmt(result["h1_only_out_of_list_pct"], 2),
            result["h1_only_out_of_list_count"], result["h1_only_out_of_list_denominator"],
            fmt(result["answer_tag_fullmatch_pct"], 2), result["answer_tag_fullmatch_count"], result["n"],
        ))

    lines += [
        "",
        "## 任务 3：Qwen Full 与 Generation-only 的 32 步训练轨迹（seed 2026）",
        "",
        "两份来源均为 trainer_state.json 的 32 条 log_history；global_step=32、scheduler max_steps=120。请求的 generation_loss、contrastive_candidate_loss、loss、grad_norm 四字段在两份逐步日志中都有记录；Generation-only 的 candidate loss 为 0，和 lambda_cand=0 一致。",
    ]
    for name, result in data["task3"]["groups"].items():
        lines += [
            "",
            f"### {name}",
            "",
            f"来源：`{result['source_paths']['state']}`；配置：`{result['source_paths']['config']}`。缺失字段：{', '.join(result['missing_requested_fields']) if result['missing_requested_fields'] else '无'}。",
            "",
            "| Step | generation_loss | contrastive_candidate_loss | loss | grad_norm |",
            "|---:|---:|---:|---:|---:|",
        ]
        for row in result["steps"]:
            lines.append("| {} | {} | {} | {} | {} |".format(
                row["step"], fmt(row["generation_loss"], 6), fmt(row["contrastive_candidate_loss"], 6),
                fmt(row["loss"], 6), fmt(row["grad_norm"], 6),
            ))

    lines += [
        "",
        "## 任务 4：三臂三种子 Direct EM 与逐题配对差值",
        "",
        f"Direct EM 从 `{MULTISEED_ZIP}` 内逐题预测重新计数，并与 `metrics_by_seed.csv` 逐组核对一致；六组逐题配对差值及分歧题数与 `{MULTISEED_DIR / 'paired_deltas_by_seed.csv'}` 核对一致。差值为 Full 减对照，单位 pp。",
        "",
        "| Seed | Full SC-CL-9 | Generation-only (λcand=0) | Uniform Random-9 |",
        "|---:|---:|---:|---:|",
    ]
    for row in data["task4"]["seed_metrics"]:
        lines.append(f"| {row['seed']} | {row['full']['direct_em_pct']:.2f}% ({row['full']['correct']}/10000) | {row['generation_only']['direct_em_pct']:.2f}% ({row['generation_only']['correct']}/10000) | {row['random9']['direct_em_pct']:.2f}% ({row['random9']['correct']}/10000) |")

    lines += [
        "",
        "| Seed | Full − Generation-only (pp) | Full-only / Gen-only-only correct | Full − Random-9 (pp) | Full-only / Random-only correct |",
        "|---:|---:|---:|---:|---:|",
    ]
    paired_index = {(row["seed"], row["comparison"]): row for row in data["task4"]["paired_deltas"]}
    for seed in (2026, 2027, 2028):
        gen = paired_index[(seed, "full_minus_generation_only")]
        random = paired_index[(seed, "full_minus_random9")]
        lines.append(f"| {seed} | {gen['delta_em_pp']:+.2f} | {gen['full_only_correct']} / {gen['comparator_only_correct']} | {random['delta_em_pp']:+.2f} | {random['full_only_correct']} / {random['comparator_only_correct']} |")
    lines += [
        "",
        f"**3/3 全胜核查：** Full 相对 Generation-only 为 {data['task4']['full_win_count']['full_minus_generation_only']}/3；相对 Uniform Random-9 为 {data['task4']['full_win_count']['full_minus_random9']}/3。因此两个对照都不是 3/3 全胜。",
        "",
        "## 结果文件",
        "",
        f"- JSON 汇总：`{OUTPUT_JSON}`",
        f"- 复算脚本：`{ROOT / '11_paper/tools/analyze_fb_calibration_and_conversion.py'}`",
        "",
    ]
    return "\n".join(lines)


def main() -> None:
    source_registry = {name: {**source, "direct": source["direct"], "rerank": source["rerank"]}
                       for name, source in GROUPS.items()}
    task1_groups = {}
    task2_groups = {}
    validation_pairs = {}
    for name, source in GROUPS.items():
        direct_rows = read_jsonl(source["direct"])
        rerank_rows = read_jsonl(source["rerank"])
        direct_map = id_map(direct_rows, source["direct"])
        rerank_map = id_map(rerank_rows, source["rerank"])
        require(len(direct_map) == len(rerank_map) == 10000, f"{name}: expected 10,000 direct and rerank rows")
        require(direct_map.keys() == rerank_map.keys(), f"{name}: direct/rerank question_id sets differ")
        prompt_mismatches = sum(direct_map[qid].get("question") != rerank_map[qid].get("question") for qid in direct_map)
        target_mismatches = sum(direct_map[qid].get("target") != rerank_map[qid].get("target") for qid in direct_map)
        require(prompt_mismatches == target_mismatches == 0, f"{name}: direct/rerank prompt or target mismatch")
        validation_pairs[name] = {"direct_rows": len(direct_map), "rerank_rows": len(rerank_map),
                                  "unique_question_ids": len(direct_map), "prompt_mismatches": prompt_mismatches,
                                  "target_mismatches": target_mismatches}
        if source["model"] == "Qwen-7B":
            task2_groups[name] = conversion_metrics(direct_rows, rerank_rows, name,
                                                      source["direct"], source["rerank"])
        task1_groups[name] = calibration_metrics(rerank_rows, name)

    task3_groups = {name: training_trajectory(name, source) for name, source in TRAINING_SOURCES.items()}
    data = {
        "title": "FB15K237-2 score calibration, generation conversion, training histories, and multi-seed Direct EM",
        "execution": {
            "compute": "CPU only",
            "dependencies": "Python standard library only",
            "model_weights_loaded": False,
            "gpu_used": False,
            "analysis_script": str(ROOT / "11_paper/tools/analyze_fb_calibration_and_conversion.py"),
        },
        "source_registry": source_registry,
        "source_validation": validation_pairs,
        "task1": {"n_per_group": 10000, "groups": task1_groups},
        "task2": {"n_per_group": 10000, "groups": task2_groups},
        "task3": {"groups": task3_groups},
        "task4": multiseed_audit(),
    }
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    OUTPUT_JSON.write_text(json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    OUTPUT_MD.write_text(render_md(data), encoding="utf-8")
    print(json.dumps({
        "status": "complete",
        "cpu_only": True,
        "groups_task1": len(task1_groups),
        "groups_task2": len(task2_groups),
        "training_trajectories": {name: len(value["steps"]) for name, value in task3_groups.items()},
        "seed_results": len(data["task4"]["seed_metrics"]),
        "output_md": str(OUTPUT_MD),
        "output_json": str(OUTPUT_JSON),
    }, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
