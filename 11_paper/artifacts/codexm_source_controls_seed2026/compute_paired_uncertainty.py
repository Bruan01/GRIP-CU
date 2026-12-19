#!/usr/bin/env python3
"""Compute paired item-bootstrap CIs and exact McNemar tests for CoDEx-M controls."""

from __future__ import annotations

import csv
import json
import math
from pathlib import Path

import numpy as np


ROOT = Path(__file__).resolve().parent
INPUT = ROOT / "paired_all_methods.csv"
OUTPUT = ROOT / "paired_inference.json"
SEED = 20261129
BOOTSTRAP_REPLICATES = 20_000
BATCH_SIZE = 128

METHODS = ("full", "random9", "frequency_matched")
COMPARISONS = (
    ("full_minus_random9", "full", "random9"),
    ("full_minus_frequency_matched", "full", "frequency_matched"),
    ("frequency_matched_minus_random9", "frequency_matched", "random9"),
)
BINARY_METRICS = ("direct_em", "h1", "h3")
ALL_METRICS = ("direct_em", "h1", "mrr", "h3", "h10")


def exact_mcnemar_two_sided(left_only: int, right_only: int) -> float:
    """Two-sided exact binomial test on discordant paired binary outcomes."""
    n = left_only + right_only
    if n == 0:
        return 1.0
    tail = sum(math.comb(n, k) for k in range(min(left_only, right_only) + 1))
    return min(1.0, 2.0 * tail / (2**n))


def holm_adjust(p_values: dict[tuple[str, str], float]) -> dict[tuple[str, str], float]:
    """Holm-adjust the planned nine tests (3 comparisons x 3 binary outcomes)."""
    ordered = sorted(p_values.items(), key=lambda item: item[1])
    m = len(ordered)
    adjusted: dict[tuple[str, str], float] = {}
    running_max = 0.0
    for index, (key, p_value) in enumerate(ordered):
        running_max = max(running_max, min(1.0, (m - index) * p_value))
        adjusted[key] = running_max
    return adjusted


def main() -> None:
    with INPUT.open(encoding="utf-8", newline="") as stream:
        rows = list(csv.DictReader(stream))
    if not rows:
        raise SystemExit("paired prediction file is empty")
    ids = [row["question_id"] for row in rows]
    if len(ids) != len(set(ids)):
        raise SystemExit("question_id values are not unique")

    ranks = {
        method: np.fromiter((int(row[f"{method}_gold_rank"]) for row in rows), dtype=np.int16)
        for method in METHODS
    }
    direct = {
        method: np.fromiter((int(row[f"{method}_direct_correct"]) for row in rows), dtype=np.int8)
        for method in METHODS
    }
    if any(np.any((values < 1) | (values > 10)) for values in ranks.values()):
        raise SystemExit("gold ranks fall outside the ten-choice candidate pool")

    outcomes = {
        method: {
            "direct_em": direct[method].astype(np.float64),
            "h1": (ranks[method] == 1).astype(np.float64),
            "mrr": 1.0 / ranks[method],
            "h3": (ranks[method] <= 3).astype(np.float64),
            "h10": (ranks[method] <= 10).astype(np.float64),
        }
        for method in METHODS
    }

    rng = np.random.default_rng(SEED)
    n = len(rows)
    p_values: dict[tuple[str, str], float] = {}
    results: dict[str, dict[str, object]] = {}
    for comparison_name, left, right in COMPARISONS:
        differences = {
            metric: outcomes[left][metric] - outcomes[right][metric]
            for metric in ALL_METRICS
        }
        bootstrap_samples = {metric: [] for metric in ALL_METRICS}
        completed = 0
        while completed < BOOTSTRAP_REPLICATES:
            batch = min(BATCH_SIZE, BOOTSTRAP_REPLICATES - completed)
            sample_indices = rng.integers(0, n, size=(batch, n), dtype=np.int32)
            for metric in ALL_METRICS:
                bootstrap_samples[metric].append(
                    differences[metric][sample_indices].mean(axis=1)
                )
            completed += batch

        comparison: dict[str, object] = {"n": n, "left": left, "right": right, "metrics": {}}
        for metric in ALL_METRICS:
            difference = differences[metric]
            samples = np.concatenate(bootstrap_samples[metric])
            metric_result: dict[str, object] = {
                "left_percent": float(outcomes[left][metric].mean() * 100.0),
                "right_percent": float(outcomes[right][metric].mean() * 100.0),
                "delta_pp": float(difference.mean() * 100.0),
                "paired_bootstrap_ci95_pp": [
                    float(np.quantile(samples, 0.025) * 100.0),
                    float(np.quantile(samples, 0.975) * 100.0),
                ],
            }
            if metric in BINARY_METRICS:
                left_values = outcomes[left][metric].astype(bool)
                right_values = outcomes[right][metric].astype(bool)
                left_only = int(np.sum(left_values & ~right_values))
                right_only = int(np.sum(~left_values & right_values))
                both_correct = int(np.sum(left_values & right_values))
                both_wrong = int(np.sum(~left_values & ~right_values))
                raw_p = exact_mcnemar_two_sided(left_only, right_only)
                p_values[(comparison_name, metric)] = raw_p
                metric_result["paired_counts"] = {
                    "both_correct": both_correct,
                    "left_only_correct": left_only,
                    "right_only_correct": right_only,
                    "both_wrong": both_wrong,
                }
                metric_result["mcnemar_exact_two_sided_p"] = raw_p
            comparison["metrics"][metric] = metric_result
        results[comparison_name] = comparison

    adjusted = holm_adjust(p_values)
    for comparison_name, _, _ in COMPARISONS:
        for metric in BINARY_METRICS:
            result = results[comparison_name]["metrics"][metric]
            result["mcnemar_holm_p_across_9_tests"] = adjusted[(comparison_name, metric)]

    output = {
        "experiment_id": "SC_REVIEW_CODEXM_SOURCE_CONTROLS_20261127",
        "dataset": "CoDEx-M",
        "seed": 2026,
        "n": n,
        "input": INPUT.name,
        "bootstrap": {
            "unit": "test question; paired arms are resampled together",
            "replicates": BOOTSTRAP_REPLICATES,
            "seed": SEED,
            "interval": "nominal percentile 95% CI",
            "familywise_adjustment": "not applied to bootstrap intervals",
        },
        "mcnemar": {
            "test": "two-sided exact binomial test on discordant question outcomes",
            "holm_family": "all 9 planned tests: 3 pairwise comparisons x direct EM/H@1/H@3",
        },
        "metrics": {
            "direct_em": "per-question direct-generation correctness",
            "h1": "1[generation-ranking gold rank == 1]",
            "mrr": "1 / generation-ranking gold rank",
            "h3": "1[generation-ranking gold rank <= 3]",
            "h10": "1[generation-ranking gold rank <= 10]",
        },
        "limitations": [
            "Intervals quantify test-question sampling uncertainty only; they do not include training-seed variance or hyperparameter-selection uncertainty.",
            "The controls use one seed and the previously validation-selected Full configuration; this is not an equal-HPO or equal-FLOPs comparison.",
            "The quota control matches Full-induced per-question log2 frequency bins; it is not an independent frequency-only sampler.",
            "Ranking is on the fixed ten-choice candidate pool, not full-relation filtered MRR.",
            "The original test split had prior project exposure; no test-based retuning was performed in this analysis.",
        ],
        "comparisons": results,
    }
    OUTPUT.write_text(json.dumps(output, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"wrote {OUTPUT} ({n} paired questions)")
    for comparison_name, _, _ in COMPARISONS:
        metrics = results[comparison_name]["metrics"]
        parts = []
        for metric in ALL_METRICS:
            value = metrics[metric]
            ci = value["paired_bootstrap_ci95_pp"]
            parts.append(f"{metric}={value['delta_pp']:+.4f}pp [{ci[0]:+.4f},{ci[1]:+.4f}]")
        print(comparison_name + ": " + "; ".join(parts))
        for metric in BINARY_METRICS:
            value = metrics[metric]
            print(
                f"  {metric}: exact p={value['mcnemar_exact_two_sided_p']:.6g}, "
                f"Holm(9)={value['mcnemar_holm_p_across_9_tests']:.6g}, "
                f"wins/losses={value['paired_counts']['left_only_correct']}/"
                f"{value['paired_counts']['right_only_correct']}"
            )


if __name__ == "__main__":
    main()
