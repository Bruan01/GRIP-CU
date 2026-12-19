#!/usr/bin/env python3
"""Paired question-level bootstrap uncertainty for the FB frequency×difficulty control."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import numpy as np


def read_csv(path: Path) -> list[dict[str, str]]:
    with path.open(newline="", encoding="utf-8") as stream:
        return list(csv.DictReader(stream))


def bootstrap_mean_ci(
    values: np.ndarray,
    *,
    n_resamples: int,
    seed: int,
    batch_size: int = 256,
) -> tuple[float, float]:
    rng = np.random.default_rng(seed)
    estimates = np.empty(n_resamples, dtype=np.float64)
    n = len(values)
    for start in range(0, n_resamples, batch_size):
        stop = min(start + batch_size, n_resamples)
        indices = rng.integers(0, n, size=(stop - start, n), dtype=np.int32)
        estimates[start:stop] = values[indices].mean(axis=1)
    low, high = np.percentile(estimates, [2.5, 97.5], method="linear")
    return float(low), float(high)


def summarize(values: np.ndarray, *, seed: int, n_resamples: int) -> dict[str, float | int]:
    low, high = bootstrap_mean_ci(values, n_resamples=n_resamples, seed=seed)
    return {
        "n": int(len(values)),
        "delta_pp": float(values.mean()),
        "ci95_percentile_low_pp": low,
        "ci95_percentile_high_pp": high,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--resamples", type=int, default=20000)
    parser.add_argument("--seed", type=int, default=20261128)
    args = parser.parse_args()

    paper = args.run_dir / "paper"
    direct_full_fd = read_csv(paper / "paired_full_vs_frequency_difficulty_matched.csv")
    direct_fd_random = read_csv(paper / "paired_frequency_difficulty_matched_vs_random.csv")
    rank_full_fd = read_csv(paper / "paired_rank_full_vs_frequency_difficulty_matched.csv")
    expected = 10000
    for name, rows in (
        ("direct_full_fd", direct_full_fd),
        ("direct_fd_random", direct_fd_random),
        ("rank_full_fd", rank_full_fd),
    ):
        qids = [row["question_id"] for row in rows]
        if len(rows) != expected or len(set(qids)) != expected:
            raise ValueError(f"{name} must contain {expected} unique paired questions")
    ids = [row["question_id"] for row in direct_full_fd]
    if [row["question_id"] for row in direct_fd_random] != ids:
        raise ValueError("direct EM pair files use different question order")
    if [row["question_id"] for row in rank_full_fd] != ids:
        raise ValueError("direct EM and ranking pair files use different question order")
    for left, right in zip(direct_full_fd, direct_fd_random):
        if left["question_sha256"] != right["question_sha256"]:
            raise ValueError("direct EM pair files disagree on question identity")

    def binary_delta(rows: list[dict[str, str]], left: str, right: str) -> np.ndarray:
        return np.asarray(
            [(int(row[left]) - int(row[right])) * 100.0 for row in rows],
            dtype=np.float64,
        )

    direct_full_fd_delta = binary_delta(
        direct_full_fd, "full_correct", "frequency_difficulty_matched_correct"
    )
    direct_fd_random_delta = binary_delta(
        direct_fd_random, "frequency_difficulty_matched_correct", "random9_correct"
    )
    h1_delta = np.asarray(
        [
            (int(row["left_rank"]) == 1) - (int(row["right_rank"]) == 1)
            for row in rank_full_fd
        ],
        dtype=np.float64,
    ) * 100.0
    h3_delta = np.asarray(
        [
            (int(row["left_rank"]) <= 3) - (int(row["right_rank"]) <= 3)
            for row in rank_full_fd
        ],
        dtype=np.float64,
    ) * 100.0
    mrr_delta = np.asarray(
        [float(row["delta_reciprocal_rank"]) * 100.0 for row in rank_full_fd],
        dtype=np.float64,
    )

    comparisons = {
        "direct_em_full_minus_frequency_difficulty_matched": direct_full_fd_delta,
        "direct_em_frequency_difficulty_matched_minus_random9": direct_fd_random_delta,
        "ranking_h1_full_minus_frequency_difficulty_matched": h1_delta,
        "ranking_h3_full_minus_frequency_difficulty_matched": h3_delta,
        "ranking_mrr_full_minus_frequency_difficulty_matched": mrr_delta,
    }
    result = {
        "method": "paired nonparametric bootstrap over test questions; percentile interval",
        "confidence_level": 0.95,
        "resamples": args.resamples,
        "bootstrap_seed": args.seed,
        "n": expected,
        "comparisons": {
            name: summarize(values, seed=args.seed + offset, n_resamples=args.resamples)
            for offset, (name, values) in enumerate(comparisons.items())
        },
        "limitations": [
            "intervals quantify question-level test-set sampling uncertainty, not training-seed variability",
            "one seed at the previously selected Full configuration",
            "historical exposure of the FB test split remains",
            "these paired differences do not identify a structure-only causal effect",
        ],
    }
    args.output_dir.mkdir(parents=True, exist_ok=True)
    (args.output_dir / "paired_uncertainty.json").write_text(
        json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )

    labels = {
        "direct_em_full_minus_frequency_difficulty_matched": "Direct EM: Full − joint-matched",
        "direct_em_frequency_difficulty_matched_minus_random9": "Direct EM: joint-matched − Random-9",
        "ranking_h1_full_minus_frequency_difficulty_matched": "Ranking H@1: Full − joint-matched",
        "ranking_h3_full_minus_frequency_difficulty_matched": "Ranking H@3: Full − joint-matched",
        "ranking_mrr_full_minus_frequency_difficulty_matched": "Ranking MRR: Full − joint-matched",
    }
    lines = [
        "# FB frequency×difficulty matched control: paired uncertainty",
        "",
        "Intervals use a paired nonparametric bootstrap over the 10,000 test questions "
        f"({args.resamples:,} resamples; seed {args.seed}; percentile 95% CI).",
        "",
        "| Metric difference | Estimate (pp) | 95% CI (pp) |",
        "|---|---:|---:|",
    ]
    for name, value in result["comparisons"].items():
        lines.append(
            f"| {labels[name]} | {value['delta_pp']:+.4f} | "
            f"[{value['ci95_percentile_low_pp']:+.4f}, "
            f"{value['ci95_percentile_high_pp']:+.4f}] |"
        )
    lines.extend(
        [
            "",
            "These intervals capture question-level sampling uncertainty only. They do not "
            "capture training-seed variability, HPO uncertainty, or historical test exposure, "
            "and they do not establish a structure-only causal effect.",
            "",
        ]
    )
    (args.output_dir / "paired_uncertainty.md").write_text(
        "\n".join(lines), encoding="utf-8"
    )
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
