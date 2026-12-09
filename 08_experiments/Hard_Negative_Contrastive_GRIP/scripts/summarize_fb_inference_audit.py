#!/usr/bin/env python3
"""Validate and summarize the FB15K237-2 inference follow-up campaign."""
from __future__ import annotations

import argparse
import csv
import json
import statistics
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[3]
FOLLOWUP_CODE = REPO / "08_experiments/Hard_Negative_Contrastive_GRIP"
sys.path[:0] = [str(FOLLOWUP_CODE / "src"), str(REPO / "13_base_method/grip-exp")]

from scipy.stats import binomtest, ttest_rel
from hard_negative_grip.decode_io import eval_samples
from hard_negative_grip.official_lists import listed_relations_from_sample
from hard_negative_grip.task_file import load_graph_record


RUN_ROOT = Path("/home/kieran/grip-cu-runs/fb_inference_audit_20261207")
FOLLOWUP_ROOT = Path("/home/kieran/grip-cu-runs/fb_phase1_followups_20261203")
MULTISEED_ROOT = Path("/home/kieran/grip-cu-runs/fb_three_arm_multiseed_20261201")
EXPECTED_COUNT = 10_000
ARMS = ("full", "random9", "generation_only")
SEEDS = (2026, 2027, 2028)


def read_json(path: Path) -> dict:
    with path.open(encoding="utf-8") as stream:
        return json.load(stream)


def read_jsonl(path: Path) -> list[dict]:
    rows = []
    with path.open(encoding="utf-8") as stream:
        for line_number, line in enumerate(stream, 1):
            if not line.strip():
                continue
            try:
                rows.append(json.loads(line))
            except json.JSONDecodeError as exc:
                raise ValueError(f"invalid JSON at {path}:{line_number}: {exc}") from exc
    return rows


def campaign_index(status: dict) -> dict[tuple[str, int, str, str], dict]:
    index = {}
    for job in status.get("jobs", []):
        key = (job["group"], int(job["seed"]), job["arm"], job["mode"])
        if key in index:
            raise ValueError(f"duplicate campaign job: {key}")
        index[key] = job
    return index


def require_summary_and_rows(job: dict, expected_qids: list[str] | None) -> tuple[dict, list[dict]]:
    summary_path = Path(job["summary_path"])
    identity_path = Path(job["identity_path"])
    predictions_path = Path(job["predictions_path"])
    if not (summary_path.is_file() and identity_path.is_file() and predictions_path.is_file()):
        raise FileNotFoundError(f"incomplete output for {job['job_id']}")
    identity = read_json(identity_path)
    if identity != job["identity"]:
        raise ValueError(f"output identity mismatch for {job['job_id']}")
    summary = read_json(summary_path)
    rows = read_jsonl(predictions_path)
    if int(summary.get("count", -1)) != EXPECTED_COUNT or len(rows) != EXPECTED_COUNT:
        raise ValueError(f"expected {EXPECTED_COUNT} rows for {job['job_id']}; got {len(rows)}")
    qids = [str(row["question_id"]) for row in rows]
    if len(set(qids)) != EXPECTED_COUNT:
        raise ValueError(f"duplicate question IDs in {job['job_id']}")
    if expected_qids is not None and qids != expected_qids:
        raise ValueError(f"question order differs for {job['job_id']}")
    for row in rows:
        options = row.get("candidate_relations")
        if not isinstance(options, list) or len(options) != 10:
            raise ValueError(f"candidate list is not ten options in {job['job_id']} / {row['question_id']}")
        if not row.get("in_list"):
            raise ValueError(f"out-of-list answer in constrained/rerank output {job['job_id']} / {row['question_id']}")
    return summary, rows


def normalized_direct_summary(path: Path) -> dict:
    source = read_json(path)
    metrics = source.get("test") or source.get("all") or source
    count = int(metrics.get("count", source.get("count", -1)))
    em = metrics.get("em_percent")
    if em is None and metrics.get("em") is not None:
        em = 100.0 * float(metrics["em"])
    if count != EXPECTED_COUNT or em is None:
        raise ValueError(f"direct evaluation count/EM missing or invalid: {path}")
    return {"count": count, "em_percent": float(em), "source": str(path)}


def direct_summary(seed: int, arm: str) -> dict:
    if seed == 2026:
        paths = {
            "full": Path("/home/kieran/grip-cu-runs/paper_retained/completion_20261104/fb15k237_2/evidence/03_summary.json"),
            "random9": Path("/home/kieran/grip-cu-runs/fb_random9_control_20261105_seed2026/evaluation/test/summary.json"),
            "generation_only": Path("/home/kieran/grip-cu-runs/sccl_review_followup_20261126/qwen_fb_generation_only/direct/summary.json"),
        }
        path = paths[arm]
    else:
        path = MULTISEED_ROOT / f"seed{seed}_{arm}/evaluation/test/summary.json"
    return normalized_direct_summary(path)


def percent(summary: dict, key: str) -> float:
    value = summary.get(key)
    if value is None:
        raise ValueError(f"missing {key} in summary")
    return float(value)


def optional_seconds(summary: dict) -> float | None:
    value = summary.get("mean_seconds_per_question")
    return None if value is None else float(value)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-root", type=Path, default=RUN_ROOT)
    parser.add_argument("--output-dir", type=Path,
                        default=REPO / "11_paper/artifacts/fb_inference_audit_20261207")
    args = parser.parse_args()

    status = read_json(args.run_root / "campaign_status.json")
    if status.get("status") != "completed":
        raise RuntimeError(f"campaign is not complete: status={status.get('status')}")
    if int(status.get("completed_jobs", -1)) != len(status.get("jobs", [])):
        raise RuntimeError("campaign status does not mark every job complete")
    jobs = campaign_index(status)
    if len(jobs) != 25:
        raise ValueError(f"expected the 25-job campaign matrix; found {len(jobs)}")

    eval_record = load_graph_record(Path(status["eval_file"]))
    eval_samples_ordered = eval_samples(eval_record)
    if len(eval_samples_ordered) != EXPECTED_COUNT:
        raise ValueError(f"test file has {len(eval_samples_ordered)} examples, expected {EXPECTED_COUNT}")
    expected_qids = [str(sample["question_id"]) for sample in eval_samples_ordered]
    expected_questions = [
        str(sample["question"][0]) if isinstance(sample["question"], (list, tuple))
        else str(sample["question"])
        for sample in eval_samples_ordered
    ]
    expected_targets = [
        [str(answer) for answer in (sample["answer"] if isinstance(sample["answer"], list) else [sample["answer"]])]
        for sample in eval_samples_ordered
    ]
    expected_candidates = [list(dict.fromkeys(listed_relations_from_sample(sample))) for sample in eval_samples_ordered]
    if any(len(options) != 10 for options in expected_candidates):
        raise ValueError("the referenced test file does not contain exactly ten candidate options per question")

    summaries: dict[tuple[str, int, str, str], dict] = {}
    rows_by_job: dict[tuple[str, int, str, str], list[dict]] = {}
    canonical_qids = expected_qids
    canonical_questions = expected_questions
    canonical_targets = expected_targets
    canonical_candidates = expected_candidates
    for key, job in jobs.items():
        summary, rows = require_summary_and_rows(job, canonical_qids)
        if ([row["question"] for row in rows] != canonical_questions
              or [row["target"] for row in rows] != canonical_targets
              or [row["candidate_relations"] for row in rows] != canonical_candidates):
            raise ValueError(f"question/gold/candidate cohort mismatch for {job['job_id']}")
        if float(summary.get("in_list_percent", 0.0)) != 100.0:
            raise ValueError(f"in_list is not 100% for {job['job_id']}")
        summaries[key] = summary
        rows_by_job[key] = rows

    # The M=30 rerank was already a complete run of this same evaluator but is
    # intentionally outside the 25-job queue (only its missing Trie was queued).
    m30_rerank_dir = FOLLOWUP_ROOT / "coarse_m30_seed2026/evaluation/rerank"
    m30_rerank = read_json(m30_rerank_dir / "summary.json")
    m30_identity = read_json(m30_rerank_dir / "identity.json")
    m30_predictions = read_jsonl(m30_rerank_dir / "predictions.jsonl")
    if len(m30_predictions) != EXPECTED_COUNT or int(m30_rerank.get("count", -1)) != EXPECTED_COUNT:
        raise ValueError("M=30 rerank is incomplete")
    if m30_identity.get("mode") != "rerank" or m30_identity.get("eval_file") != status.get("eval_file"):
        raise ValueError("M=30 rerank identity is not from the common test cohort")
    if m30_identity.get("adapter_sha256") != jobs[("phase1", 2026, "coarse_m30", "trie")]["identity"]["adapter_sha256"]:
        raise ValueError("M=30 Trie/Rerank checkpoint hashes do not match")
    if [str(row["question_id"]) for row in m30_predictions] != canonical_qids:
        raise ValueError("M=30 rerank question order differs from the campaign")
    if ([row.get("question") for row in m30_predictions] != canonical_questions
            or [row.get("target") for row in m30_predictions] != canonical_targets
            or [row.get("candidate_relations") for row in m30_predictions] != canonical_candidates):
        raise ValueError("M=30 rerank question/gold/candidate content differs from the campaign cohort")
    if any(not row.get("in_list") for row in m30_predictions):
        raise ValueError("M=30 rerank has an out-of-list answer")

    phase1_direct = {
        "Full": FOLLOWUP_ROOT / "direct_full/qwen_full_seed2026/summary.json",
        "TF-CL": FOLLOWUP_ROOT / "tf_cl_seed2026/evaluation/direct/summary.json",
        "SimPO listwise": FOLLOWUP_ROOT / "simpo_listwise_seed2026/evaluation/direct/summary.json",
        "Hard-pairwise SimPO": FOLLOWUP_ROOT / "hard_pairwise_simpo_seed2026/evaluation/direct/summary.json",
        "M=30": FOLLOWUP_ROOT / "coarse_m30_seed2026/evaluation/direct/summary.json",
    }
    phase1_map = {
        "Full": ("multiseed", 2026, "full"),
        "TF-CL": ("phase1", 2026, "tf_cl"),
        "SimPO listwise": ("phase1", 2026, "simpo_listwise"),
        "Hard-pairwise SimPO": ("phase1", 2026, "hard_pairwise_simpo"),
        "M=30": ("phase1", 2026, "coarse_m30"),
    }
    phase1_rows = []
    for label, prefix in phase1_map.items():
        direct = normalized_direct_summary(phase1_direct[label])
        group, seed, arm = prefix
        trie = summaries[(group, seed, arm, "trie")]
        rerank = m30_rerank if label == "M=30" else summaries[(group, seed, arm, "rerank")]
        phase1_rows.append({
            "method": label,
            "direct_em_percent": percent(direct, "em_percent"),
            "trie_em_percent": percent(trie, "em_percent"),
            "trie_in_list_percent": percent(trie, "in_list_percent"),
            "trie_seconds_per_question": float(trie["mean_seconds_per_question"]),
            "rerank_h1_percent": percent(rerank, "rerank_h1_percent"),
            "rerank_in_list_percent": percent(rerank, "in_list_percent"),
            "rerank_mrr_percent": percent(rerank, "rerank_mrr_percent"),
            "rerank_h3_percent": percent(rerank, "rerank_h3_percent"),
            "mean_gold_margin": float(rerank["mean_gold_vs_best_negative_margin"]),
            "rerank_seconds_per_question": optional_seconds(rerank),
        })

    seed_rows = []
    seed_summaries: dict[str, dict[str, list[float]]] = {}
    for arm in ARMS:
        seed_summaries[arm] = {key: [] for key in ("direct_em_percent", "trie_em_percent", "rerank_h1_percent", "rerank_mrr_percent", "rerank_h3_percent", "mean_gold_margin")}
    for seed in SEEDS:
        for arm in ARMS:
            direct = direct_summary(seed, arm)
            trie = summaries[("multiseed", seed, arm, "trie")]
            rerank = summaries[("multiseed", seed, arm, "rerank")]
            result = {
                "seed": seed,
                "arm": arm,
                "direct_em_percent": percent(direct, "em_percent"),
                "trie_em_percent": percent(trie, "em_percent"),
                "trie_in_list_percent": percent(trie, "in_list_percent"),
                "trie_seconds_per_question": float(trie["mean_seconds_per_question"]),
                "rerank_h1_percent": percent(rerank, "rerank_h1_percent"),
                "rerank_in_list_percent": percent(rerank, "in_list_percent"),
                "rerank_mrr_percent": percent(rerank, "rerank_mrr_percent"),
                "rerank_h3_percent": percent(rerank, "rerank_h3_percent"),
                "mean_gold_margin": float(rerank["mean_gold_vs_best_negative_margin"]),
                "rerank_seconds_per_question": optional_seconds(rerank),
            }
            seed_rows.append(result)
            for metric in seed_summaries[arm]:
                seed_summaries[arm][metric].append(float(result[metric]))

    summary_stats = {}
    for arm in ARMS:
        summary_stats[arm] = {}
        for metric, values in seed_summaries[arm].items():
            summary_stats[arm][metric] = {
                "mean": statistics.fmean(values),
                "sd_sample": statistics.stdev(values),
                "n_training_seeds": len(values),
            }

    # Training seeds, not 30,000 query rows, are the primary inferential units.
    run_level_tests = {}
    query_level_tests = {}
    for control in ("random9", "generation_only"):
        run_level_tests[control] = {}
        query_level_tests[control] = {}
        for metric in ("trie_em_percent", "rerank_h1_percent", "rerank_mrr_percent"):
            full = seed_summaries["full"][metric]
            other = seed_summaries[control][metric]
            test = ttest_rel(full, other)
            differences = [float(a - b) for a, b in zip(full, other)]
            nonzero = [difference for difference in differences if difference != 0.0]
            positive = sum(difference > 0.0 for difference in nonzero)
            sign_p = float(binomtest(positive, len(nonzero), 0.5, alternative="two-sided").pvalue) if nonzero else 1.0
            run_level_tests[control][metric] = {
                "full_minus_control_pp_by_seed": differences,
                "mean_difference_pp": statistics.fmean(differences),
                "t_statistic": float(test.statistic),
                "p_value": float(test.pvalue),
                "exact_paired_sign_test_p": sign_p,
                "nonzero_seed_differences": len(nonzero),
                "degrees_of_freedom": len(full) - 1,
                "n_training_seeds": len(full),
            }
        for mode in ("trie", "rerank"):
            by_seed = []
            for seed in SEEDS:
                full_rows = rows_by_job[("multiseed", seed, "full", mode)]
                control_rows = rows_by_job[("multiseed", seed, control, mode)]
                b = sum(bool(a["correct"]) and not bool(b["correct"]) for a, b in zip(full_rows, control_rows))
                c = sum(not bool(a["correct"]) and bool(b["correct"]) for a, b in zip(full_rows, control_rows))
                p_value = float(binomtest(min(b, c), b + c, 0.5, alternative="two-sided").pvalue) if b + c else 1.0
                by_seed.append({"seed": seed, "full_only_correct": b, "control_only_correct": c, "mcnemar_exact_p": p_value})
            query_level_tests[control][mode] = {
                "paired_fixed_checkpoint_queries_only_secondary": True,
                "by_seed": by_seed,
                "warning": "Query-level tests are kept separate for each fixed checkpoint; no pooling across seeds. They do not estimate training-seed variance and must not replace the run-level test.",
            }

    args.output_dir.mkdir(parents=True, exist_ok=True)
    with (args.output_dir / "phase1_inference_metrics.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(phase1_rows[0]))
        writer.writeheader(); writer.writerows(phase1_rows)
    with (args.output_dir / "multiseed_inference_metrics.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(seed_rows[0]))
        writer.writeheader(); writer.writerows(seed_rows)
    stats_out = {
        "schema": "fb-inference-audit-statistics-v1",
        "n_queries_per_seed": EXPECTED_COUNT,
        "primary_unit": "training_seed",
        "primary_n": len(SEEDS),
        "seed_level_summary_mean_sd": summary_stats,
        "paired_seed_level_t_tests": run_level_tests,
        "secondary_query_level_mcnemar": query_level_tests,
        "statistical_caveat": "Only three training seeds per arm; paired t-tests have 2 degrees of freedom and low power. Do not treat 30,000 query predictions as 30,000 independent training runs.",
    }
    (args.output_dir / "multiseed_inference_stats.json").write_text(json.dumps(stats_out, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    md = [
        "# FB15K237-2 推理核查结果",
        "",
        "全表基于同一 10,000 题测试集。Trie/Rerank 的 in-list 应为 100%；Direct EM 来自已保存的 direct-evaluation summaries。M=30 Rerank 复用同检查点、同评测器的既有完整输出。",
        "",
        "## Phase 1 候选损失与 M=30",
        "",
        "| 方法 | Direct EM | Trie EM | Trie in-list | Rerank H@1 | Rerank MRR | Rerank H@3 | Gold margin |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for row in phase1_rows:
        md.append(f"| {row['method']} | {row['direct_em_percent']:.2f} | {row['trie_em_percent']:.2f} | {row['trie_in_list_percent']:.2f} | {row['rerank_h1_percent']:.2f} | {row['rerank_mrr_percent']:.2f} | {row['rerank_h3_percent']:.2f} | {row['mean_gold_margin']:.6f} |")
    md += ["", "## 三臂九 adapter", "", "| Seed | Arm | Direct EM | Trie EM | Trie in-list | Rerank H@1 | MRR | H@3 | Gold margin |", "|---:|---|---:|---:|---:|---:|---:|---:|---:|"]
    for row in seed_rows:
        md.append(f"| {row['seed']} | {row['arm']} | {row['direct_em_percent']:.2f} | {row['trie_em_percent']:.2f} | {row['trie_in_list_percent']:.2f} | {row['rerank_h1_percent']:.2f} | {row['rerank_mrr_percent']:.2f} | {row['rerank_h3_percent']:.2f} | {row['mean_gold_margin']:.6f} |")
    md += ["", "### Seed-level mean ± sample SD", "", "| Arm | Direct EM | Trie EM | Rerank H@1 | Rerank MRR |", "|---|---:|---:|---:|---:|"]
    for arm in ARMS:
        def fmt(metric: str) -> str:
            item = summary_stats[arm][metric]
            return f"{item['mean']:.2f} ± {item['sd_sample']:.2f}"
        md.append(f"| {arm} | {fmt('direct_em_percent')} | {fmt('trie_em_percent')} | {fmt('rerank_h1_percent')} | {fmt('rerank_mrr_percent')} |")
    md += ["", "### 配对训练种子检验", "", "| 指标 | 对照 | Full−对照逐种子差值（pp） | 平均差（pp） | 配对 t 检验 p | 精确符号检验 p |", "|---|---|---|---:|---:|---:|"]
    for control in ("random9", "generation_only"):
        for metric in ("trie_em_percent", "rerank_h1_percent", "rerank_mrr_percent"):
            test = run_level_tests[control][metric]
            differences = ", ".join(f"{value:+.2f}" for value in test["full_minus_control_pp_by_seed"])
            md.append(f"| {metric} | {control} | {differences} | {test['mean_difference_pp']:+.2f} | {test['p_value']:.4f} | {test['exact_paired_sign_test_p']:.4f} |")
    md += [
        "",
        "Run-level comparisons use paired tests across the three training seeds. Query-level McNemar results, if consulted, are secondary fixed-checkpoint comparisons and do not estimate seed variance. With n=3, t-tests have 2 degrees of freedom and low power.",
        "",
        "## Low-cost audits",
        "",
        "Llama boundary sample and M=30 uniform-pool scope are recorded in `llama_full_trie_rerank_error_sample.json` and `m30_sampler_scope_audit.json`.",
        "",
    ]
    (args.output_dir / "RESULTS.md").write_text("\n".join(md), encoding="utf-8")
    print(json.dumps({
        "status": "validated_and_summarized",
        "campaign_jobs": len(jobs),
        "phase1_rows": len(phase1_rows),
        "multiseed_rows": len(seed_rows),
        "output_dir": str(args.output_dir),
        "full_vs_random9_trie_p": run_level_tests["random9"]["trie_em_percent"]["p_value"],
        "full_vs_generation_only_trie_p": run_level_tests["generation_only"]["trie_em_percent"]["p_value"],
        "full_vs_random9_rerank_p": run_level_tests["random9"]["rerank_h1_percent"]["p_value"],
        "full_vs_generation_only_rerank_p": run_level_tests["generation_only"]["rerank_h1_percent"]["p_value"],
    }, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
