"""Analyze the fixed Llama FB15k-237 pair after generation or candidate scoring."""

import argparse
from collections import Counter, defaultdict
import json
import math
from pathlib import Path
import random
import re

import numpy as np

from hard_negative_grip.decode_io import eval_samples, load_jsonl, write_jsonl
from hard_negative_grip.official_lists import listed_relations_from_sample
from hard_negative_grip.paired_stats import mcnemar_exact, normalize_answer

ARMS = ("b1", "soft_mix_1")
STATES = ("correct", "in_list_error", "out_of_list_error")
SEED = 2026


def write_json(path, value):
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n")
    temporary.replace(path)


def load_predictions(path, samples):
    predictions = {}
    for row in load_jsonl(path):
        key = row["question_id"]
        sample = samples[key]
        if key in predictions or row["split"] != "test":
            raise ValueError(f"Unexpected prediction {key} in {path}")
        if row["question"] != sample["question"] or row["target"] != [sample["answer"]]:
            raise ValueError(f"Different prompt or gold answer at {path}/{key}")
        predictions[key] = row
    if samples.keys() != predictions.keys():
        raise ValueError(f"Incomplete predictions in {path}")
    return predictions


def summarize(correct, relation_ids):
    by_relation = defaultdict(list)
    for key, passed in correct.items():
        by_relation[relation_ids[key]].append(int(passed))
    means = [sum(outcomes) / len(outcomes) for outcomes in by_relation.values()]
    return {
        "n": len(correct),
        "correct": sum(correct.values()),
        "micro_accuracy": sum(correct.values()) / len(correct),
        "relation_macro_accuracy": sum(means) / len(means),
        "n_test_relations": len(means),
        "by_relation": {r: {"n": len(a), "correct": sum(a)} for r, a in sorted(by_relation.items())},
    }


def answer_state(row, candidates):
    if row["official_correct"]:
        return STATES[0]
    return STATES[1] if normalize_answer(row["official_response"]) in candidates else STATES[2]


def outside_type(row, vocabulary):
    if row["correct"]:
        return "gold_recovered_by_relaxed_parser"
    normalized = normalize_answer(row["official_response"])
    if not normalized:
        return "no_official_answer"
    if normalized in vocabulary:
        return "other_canonical_relation"
    return "unmapped_answer_text"


def multiple_listed_answers(row, labels):
    parts = {normalize_answer(value) for value in re.split(r"[;,\n]", row["official_response"])}
    return parts if len(parts) > 1 and parts <= labels else set()


def audit_generation(samples, candidates, relation_ids, vocabulary, greedy, run_dir):
    categories = {arm: Counter() for arm in ARMS}
    multiple_answers = {arm: Counter(total=0, contains_gold=0) for arm in ARMS}
    matrix = {left: {right: 0 for right in STATES} for left in STATES}
    cohorts = defaultdict(Counter)
    multiple_by_cohort = defaultdict(Counter)
    cases_by_group = defaultdict(list)
    for key, sample in samples.items():
        labels = {normalize_answer(label) for label in candidates[key]}
        gold_label = normalize_answer(sample["answer"])
        before, after = (answer_state(greedy[arm][key], labels) for arm in ARMS)
        matrix[before][after] += 1
        for arm, state in zip(ARMS, (before, after), strict=True):
            if state == STATES[2]:
                row = greedy[arm][key]
                categories[arm][outside_type(row, vocabulary)] += 1
                multiple = multiple_listed_answers(row, labels)
                if multiple:
                    multiple_answers[arm].update(total=1, contains_gold=int(gold_label in multiple))
        if after == STATES[2] and before in STATES[:2]:
            row = greedy["soft_mix_1"][key]
            category = outside_type(row, vocabulary)
            cohorts[before][category] += 1
            multiple = multiple_listed_answers(row, labels)
            if multiple:
                multiple_by_cohort[before].update(total=1, contains_gold=int(gold_label in multiple))
            cases_by_group[before, category].append({
                "question_id": key,
                "b1_state": before,
                "automatic_category": category,
                "gold": sample["answer"],
                "candidates": candidates[key],
                "prompt": sample["question"],
                "official_response": row["official_response"],
                "relaxed_response": row["response"],
                "raw_response": row["raw_response"],
            })
    expected = [[7472, 205, 640], [899, 299, 324], [71, 4, 86]]
    if [list(matrix[state].values()) for state in STATES] != expected:
        raise ValueError("Error transitions differ from the archived primary comparison")

    metrics = {
        arm: summarize({key: row["official_correct"] for key, row in greedy[arm].items()}, relation_ids)
        for arm in ARMS
    }
    result = {
        "dataset": "FB15k-237",
        "backbone": "Llama-3.1-8B-Instruct",
        "seed": SEED,
        "stage": "automatic_generation_audit",
        "n": len(samples),
        "transition_counts": matrix,
        "greedy": metrics,
        "out_of_list_categories": categories,
        "soft_mix_1_new_out_of_list_by_b1_state": dict(cohorts),
        "multiple_listed_answers": multiple_answers,
        "soft_mix_1_multiple_listed_answers_by_b1_state": dict(multiple_by_cohort),
    }
    rng = random.Random(SEED)
    sample_cases = [
        row for group in sorted(cases_by_group)
        for row in rng.sample(cases_by_group[group], k=min(8, len(cases_by_group[group])))
    ]
    write_json(run_dir / "generation_audit.json", result)
    write_jsonl(run_dir / "generation_audit_sample.jsonl", sample_cases)
    print(json.dumps({
        "n": len(samples), "transition_counts": matrix, "out_of_list_categories": categories,
        "soft_mix_1_new_out_of_list_by_b1_state": dict(cohorts), "sample_cases": len(sample_cases),
        "multiple_listed_answers": multiple_answers,
        "soft_mix_1_multiple_listed_answers_by_b1_state": dict(multiple_by_cohort),
    }, indent=2))


def rank_outcomes(predictions, candidates):
    outcomes = {}
    ties = 0
    for key, row in predictions.items():
        scores = row["scores"]
        if list(scores) != candidates[key] or not all(math.isfinite(score) for score in scores.values()):
            raise ValueError(f"Candidate names/order or scores do not match the run contract: {key}")
        predicted = max(scores, key=scores.get)
        correct = normalize_answer(predicted) == normalize_answer(row["target"][0])
        if predicted != row["response"] or correct != row["correct"]:
            raise ValueError(f"Candidate Top-1 or EM differs from recomputed value: {key}")
        outcomes[key] = correct
        ties += sum(score == scores[predicted] for score in scores.values()) > 1
    return outcomes, ties


def paired_effect(b1, soft):
    changes = Counter(int(soft[key]) - int(b1[key]) for key in b1)
    n = len(b1)
    rng = np.random.default_rng(SEED)
    draws = rng.multinomial(n, [changes[x] / n for x in (-1, 0, 1)], size=10000)
    interval = np.quantile((draws[:, 2] - draws[:, 0]) / n, [0.025, 0.975])
    return {
        "gains": changes[1],
        "regressions": changes[-1],
        "delta": (changes[1] - changes[-1]) / n,
        "paired_bootstrap_95": interval.tolist(),
        "mcnemar_exact": mcnemar_exact(changes[1], changes[-1]),
    }


def compare_ranking(samples, candidates, relation_ids, greedy, run_dir):
    outcomes, metrics = {}, {}
    for arm in ARMS:
        predictions = load_predictions(run_dir / arm / "predictions_closed_set.jsonl", samples)
        ranked, ties = rank_outcomes(predictions, candidates)
        outcomes[arm] = ranked
        generation = {key: row["official_correct"] for key, row in greedy[arm].items()}
        out_ids = [
            key for key, row in greedy[arm].items()
            if answer_state(row, {normalize_answer(label) for label in candidates[key]}) == STATES[2]
        ]
        metrics[arm] = {
            "greedy": summarize(generation, relation_ids),
            "candidate_top1": summarize(ranked, relation_ids),
            "ties_at_top": ties,
            "out_of_list_under_greedy": len(out_ids),
            "candidate_top1_correct_on_greedy_out_of_list": sum(ranked[key] for key in out_ids),
        }
    result = {
        "dataset": "FB15k-237",
        "backbone": "Llama-3.1-8B-Instruct",
        "seed": SEED,
        "n": len(samples),
        "cand_per_question": 10,
        "score": "mean next-token log probability of relation text",
        "tie_break": "first in original candidate list",
        "metrics": metrics,
        "paired_candidate_top1": paired_effect(outcomes["b1"], outcomes["soft_mix_1"]),
        "paired_greedy": paired_effect(*[
            {key: row["official_correct"] for key, row in greedy[arm].items()} for arm in ARMS
        ]),
    }
    write_json(run_dir / "paired_candidate_results.json", result)
    print(json.dumps({
        "b1_top1": metrics["b1"]["candidate_top1"]["micro_accuracy"],
        "soft_mix_top1": metrics["soft_mix_1"]["candidate_top1"]["micro_accuracy"],
        "paired_candidate_top1": result["paired_candidate_top1"],
    }, indent=2))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("experiment", type=Path)
    parser.add_argument("run_dir", type=Path)
    parser.add_argument("--generation-only", action="store_true")
    args = parser.parse_args()
    dataset = args.experiment / "data/fb15k237/recurrent_relation_prediction_full.json"
    test = eval_samples(json.loads(dataset.read_text()), ("test",))
    samples = {row["question_id"]: row for row in test}
    if len(test) != 10000 or len(samples) != len(test):
        raise ValueError("Expected the 10,000 unique FB15k-237 main-test questions")
    candidates = {key: listed_relations_from_sample(row) for key, row in samples.items()}
    if any(len(v) != 10 or len(set(v)) != 10 or samples[k]["answer"] not in v for k, v in candidates.items()):
        raise ValueError("Every original test list must contain 10 unique candidates including the gold label")
    relation_ids = {key: row["source_relation_id"] for key, row in samples.items()}
    prior = args.experiment / "results/runs/ccfb_llama3_1_seed2026/fb15k237/test"
    greedy = {
        arm: load_predictions(prior / arm / "predictions_correct.jsonl", samples) for arm in ARMS
    }
    if args.generation_only:
        relation_map = args.experiment / "data/raw_datasets/fb15k237/rel2text.json"
        vocabulary = {normalize_answer(name) for name in json.loads(relation_map.read_text()).values()}
        audit_generation(samples, candidates, relation_ids, vocabulary, greedy, args.run_dir)
    else:
        compare_ranking(samples, candidates, relation_ids, greedy, args.run_dir)


if __name__ == "__main__":
    main()
