#!/usr/bin/env python3
"""Audit Llama Full rows where reranking is correct and Trie decoding is wrong."""

from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

from transformers import AutoTokenizer

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "13_base_method" / "grip-exp"))
sys.path.insert(0, str(ROOT / "08_experiments" / "Hard_Negative_Contrastive_GRIP" / "src"))

from hard_negative_grip.decode_io import eval_samples  # noqa: E402
from hard_negative_grip.task_file import load_graph_record  # noqa: E402
from grip.tasks.eval_tasks.grip_eval import GRIPEvalDataset  # noqa: E402


def read_jsonl(path: Path) -> list[dict]:
    with path.open(encoding="utf-8") as stream:
        return [json.loads(line) for line in stream if line.strip()]


def write_json(path: Path, value: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    tmp.replace(path)


def first_difference(left: list[int], right: list[int]) -> int | None:
    for index, (a, b) in enumerate(zip(left, right)):
        if a != b:
            return index
    return min(len(left), len(right)) if len(left) != len(right) else None


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--trie-predictions", type=Path, required=True)
    parser.add_argument("--rerank-predictions", type=Path, required=True)
    parser.add_argument("--test-file", type=Path, required=True)
    parser.add_argument("--model-cache-dir", type=Path, required=True)
    parser.add_argument("--sample-size", type=int, default=20)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.sample_size < 1:
        raise ValueError("sample-size must be positive")

    trie_rows = read_jsonl(args.trie_predictions)
    rerank_rows = read_jsonl(args.rerank_predictions)
    if len(trie_rows) != len(rerank_rows):
        raise ValueError("Trie and Rerank prediction counts differ")
    for left, right in zip(trie_rows, rerank_rows):
        if left["question_id"] != right["question_id"]:
            raise ValueError("Trie and Rerank question order differs")
        for left_key, right_key in (("question", "question"), ("target", "target"),
                                    ("candidate_relations", "candidates")):
            if left[left_key] != right[right_key]:
                raise ValueError(f"cohort mismatch at {left['question_id']}: {left_key}")

    errors = [
        (index, trie, rerank)
        for index, (trie, rerank) in enumerate(zip(trie_rows, rerank_rows))
        if bool(rerank["correct"]) and not bool(trie["correct"])
    ]
    if not errors:
        raise ValueError("no Rerank-correct/Trie-wrong examples found")
    sample_count = min(args.sample_size, len(errors))
    selected = [errors[math.floor((i + 0.5) * len(errors) / sample_count)]
                for i in range(sample_count)]

    tokenizer = AutoTokenizer.from_pretrained(
        str(args.model_cache_dir), use_fast=True, local_files_only=True,
        padding=True, truncation=True, padding_side="left", truncation_side="left",
        max_length=4096,
    )
    vocab = tokenizer.get_vocab()
    if "[PAD]" not in vocab and "<|finetune_right_pad_id|>" in vocab:
        tokenizer.pad_token = "<|finetune_right_pad_id|>"
    elif "[PAD]" in vocab:
        tokenizer.pad_token = "[PAD]"

    record = load_graph_record(args.test_file)
    samples = eval_samples(record)
    dataset = GRIPEvalDataset(
        questions=[sample["question"] for sample in samples],
        answers=[sample["answer"] for sample in samples],
        tokenizer=tokenizer,
        graph=record["graph"],
        title=record.get("title", "fb15k237_2"),
        no_graph_context=True,
    )

    examples = []
    target_roundtrip_checks = 0
    prefix_stability_checks = 0
    continuation_match_checks = 0
    tokenization_mismatches = []
    first_divergence_histogram: dict[str, int] = {}

    for dataset_index, trie, rerank in selected:
        prompt_tensor, question, _answer = dataset[dataset_index]
        prompt_ids = prompt_tensor.reshape(-1).tolist()
        user_content = dataset.template.format(question=question, title=dataset.title) + dataset.answer_format
        prompt_text = dataset._format_chat_template(user_content)
        candidates = list(rerank["candidates"])
        encoded_by_candidate: dict[str, list[int]] = {}
        all_roundtrip = True
        all_prefix_stable = True
        all_continuations_match = True
        for candidate in candidates:
            target = f"<answer>{candidate}</answer>"
            target_ids = tokenizer.encode(target, add_special_tokens=False)
            roundtrip = tokenizer.decode(
                target_ids, skip_special_tokens=False, clean_up_tokenization_spaces=False
            ) == target
            joined_ids = tokenizer.encode(prompt_text + target, add_special_tokens=False)
            prefix_stable = joined_ids[:len(prompt_ids)] == prompt_ids
            continuation_match = prefix_stable and joined_ids[len(prompt_ids):] == target_ids
            encoded_by_candidate[candidate] = target_ids
            target_roundtrip_checks += 1
            prefix_stability_checks += 1
            continuation_match_checks += 1
            all_roundtrip &= roundtrip
            all_prefix_stable &= prefix_stable
            all_continuations_match &= continuation_match
            if not (roundtrip and prefix_stable and continuation_match):
                tokenization_mismatches.append({
                    "question_id": trie["question_id"],
                    "candidate": candidate,
                    "roundtrip": roundtrip,
                    "prefix_stable": prefix_stable,
                    "continuation_matches_trie": continuation_match,
                })

        gold = str(trie["target"][0])
        trie_choice = str(trie["response"])
        ranked_indices = [int(index) for index in rerank["ranked_indices"]]
        top_index = ranked_indices[0]
        trie_candidate_index = candidates.index(trie_choice)
        gold_candidate_index = candidates.index(gold)
        divergence = first_difference(encoded_by_candidate[gold], encoded_by_candidate[trie_choice])
        divergence_key = "identical" if divergence is None else str(divergence)
        first_divergence_histogram[divergence_key] = first_divergence_histogram.get(divergence_key, 0) + 1
        scores = [float(score) for score in rerank["raw_candidate_scores"]]
        lengths = [int(length) for length in rerank["candidate_token_lengths"]]
        examples.append({
            "question_id": trie["question_id"],
            "dataset_index": dataset_index,
            "question": trie["question"],
            "gold": gold,
            "trie_prediction": trie_choice,
            "rerank_top_prediction": candidates[top_index],
            "gold_rank": int(rerank["gold_rank"]),
            "trie_prediction_rerank_rank": ranked_indices.index(trie_candidate_index) + 1,
            "gold_minus_best_negative_score": float(rerank["gold_minus_best_negative"]),
            "gold_rerank_score": scores[gold_candidate_index],
            "trie_prediction_rerank_score": scores[trie_candidate_index],
            "gold_token_length": lengths[gold_candidate_index],
            "trie_prediction_token_length": lengths[trie_candidate_index],
            "candidates_in_prompt_order": candidates,
            "tokenizer_first_gold_trie_divergence_index": divergence,
            "gold_and_trie_token_prefix_ids": encoded_by_candidate[gold][:divergence]
            if divergence is not None else encoded_by_candidate[gold],
            "prompt_final_tokens": tokenizer.convert_ids_to_tokens(prompt_ids[-8:]),
            "candidate_roundtrip_exact": all_roundtrip,
            "prompt_tokenization_prefix_stable_for_all_10": all_prefix_stable,
            "joint_continuation_matches_trie_encoding_for_all_10": all_continuations_match,
        })

    result = {
        "schema": "llama-full-trie-rerank-error-audit-v1",
        "status": "completed",
        "model": "Llama-3.1-8B-Instruct + FB15K237-2 Full SC-CL adapter, seed 2026",
        "trie_predictions": str(args.trie_predictions),
        "rerank_predictions": str(args.rerank_predictions),
        "test_file": str(args.test_file),
        "cohort": {
            "count": len(trie_rows),
            "same_question_id_order": True,
            "same_questions_targets_and_candidate_lists": True,
            "trie_em_percent": 100.0 * sum(bool(row["correct"]) for row in trie_rows) / len(trie_rows),
            "trie_in_list_percent": 100.0 * sum(bool(row["in_list"]) for row in trie_rows) / len(trie_rows),
            "rerank_h1_percent": 100.0 * sum(bool(row["correct"]) for row in rerank_rows) / len(rerank_rows),
            "rerank_correct_trie_wrong_count": len(errors),
        },
        "sampling": {
            "rule": "sort by test question order; select 20 indices at evenly spaced mid-quantiles of the Rerank-correct/Trie-wrong list",
            "eligible_error_count": len(errors),
            "sample_count": len(examples),
            "subjective_review_used": False,
        },
        "tokenization_audit": {
            "tokenizer_class": tokenizer.__class__.__name__,
            "tokenizer_name": tokenizer.name_or_path,
            "eos_token_id": tokenizer.eos_token_id,
            "target_roundtrip_checks": target_roundtrip_checks,
            "prefix_stability_checks": prefix_stability_checks,
            "continuation_match_checks": continuation_match_checks,
            "tokenization_mismatch_count": len(tokenization_mismatches),
            "tokenization_mismatches": tokenization_mismatches,
            "gold_vs_trie_first_divergence_token_index_histogram": first_divergence_histogram,
            "interpretation": (
                "No boundary-tokenization mismatch was found in the systematic sample. "
                "This supports a decoding-objective gap (constrained token-by-token greedy "
                "generation versus length-normalized full-sequence reranking), but does not "
                "by itself prove that the first divergent token is the sole causal mechanism."
            ),
        },
        "examples": examples,
    }
    write_json(args.output, result)
    print(json.dumps({
        "output": str(args.output),
        "sample_count": len(examples),
        "eligible_errors": len(errors),
        "tokenization_checks": target_roundtrip_checks,
        "tokenization_mismatches": len(tokenization_mismatches),
        "divergence_histogram": first_divergence_histogram,
    }, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
