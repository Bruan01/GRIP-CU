#!/usr/bin/env python3
"""CPU-only preparation for TF-CL and cached-score top-M banks."""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import random
import sys
from datetime import datetime, timezone
from collections import Counter
from pathlib import Path

import numpy as np

HNG = Path(__file__).resolve().parents[1]
ROOT = HNG.parents[1]
sys.path[:0] = [str(HNG / "src"), str(HNG / "scripts"), str(ROOT / "13_base_method/grip-exp")]

from hard_negative_grip.counterfactuals import (
    STRUCTURE_COUNTERFACTUAL_SOURCE,
    load_train_relation_profiles,
    relation_profile_similarity,
    score_violation,
)
from hard_negative_grip.frozen_random import score_groups, pool_digest
from hard_negative_grip.matched_control import read_json, sha256, write_json
from hard_negative_grip.official_lists import (
    load_relation_text_mapping,
    load_train_relation_order,
    load_triples,
)
from hard_negative_grip.task_file import (
    assistant_gold,
    load_json_payload,
    load_relation_eligibility,
    original_question_ids_from_payload,
    train_relation_alias_index,
)
from hard_negative_grip.candidates import parse_listed_relations
from hard_negative_grip.tf_cl import target_frequency_matched_bank_row, validate_tf_cl_manifest


SOURCE_RUN = Path("/home/kieran/grip-cu-runs/fb_random9_control_20261105_seed2026")
OUTPUT_ROOT = Path("/home/kieran/grip-cu-runs/fb_phase1_followups_20261203")
RHO = 1.0 / 3.0
K = 9


def jsonl_rows(path: Path):
    with path.open(encoding="utf-8") as stream:
        for line_number, line in enumerate(stream, 1):
            if line.strip():
                row = json.loads(line)
                if not isinstance(row, dict):
                    raise ValueError(f"{path}:{line_number}: expected JSON object")
                yield row


def write_jsonl(path: Path, rows) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_name(path.name + ".tmp")
    with temp.open("w", encoding="utf-8") as stream:
        for row in rows:
            stream.write(json.dumps(row, ensure_ascii=False) + "\n")
    temp.replace(path)


def load_common():
    inputs = SOURCE_RUN / "inputs"
    task_path = inputs / "task.json"
    raw = inputs / "raw"
    task = load_json_payload(task_path)
    texts = list(task["qa_samples"])
    qids = original_question_ids_from_payload(task, len(texts))
    if qids is None:
        qids = [f"task_qa:{index}" for index in range(len(texts))]
    eligibility = load_relation_eligibility(
        inputs / "relation_eligibility.json", task_path, raw
    )
    pools = {str(row["question_id"]): row for row in jsonl_rows(SOURCE_RUN / "bank/pool_audit.jsonl")}
    vocabulary = load_train_relation_order(raw, relation_text_file=raw / "rel2text.json")
    mapping = load_relation_text_mapping(raw / "rel2text.json")
    frequencies = dict(Counter(mapping.get(r, r) for _, r, _ in load_triples(raw / "train.txt")))
    alias = train_relation_alias_index(vocabulary)
    if len(texts) != 12136 or len(eligibility) != 3109 or set(pools) != eligibility:
        raise ValueError("source task, eligible-question gate, or legal-pool coverage changed")
    if set(frequencies) != set(vocabulary) or len(vocabulary) != 233:
        raise ValueError("train-only frequency vocabulary differs from frozen FB protocol")
    return inputs, task, texts, qids, eligibility, pools, vocabulary, frequencies, alias


def prepare_tf_cl(*, seed: int, tau_f: float, output: Path) -> dict:
    inputs, task, texts, qids, eligibility, pools, vocabulary, frequencies, alias = load_common()
    output.mkdir(parents=True, exist_ok=True)
    bank = {}
    audits = []
    prompt_counts = Counter()
    qid_to_text = dict(zip(qids, texts))
    for index, (qid, text) in enumerate(zip(qids, texts)):
        prompt_counts[len(parse_listed_relations(text.split("<answer>", 1)[0]))] += 1
        if qid not in eligibility:
            continue
        gold = assistant_gold(text)
        matched = alias.get(gold)
        pool = pools[qid]
        if matched is None or pool["question_id"] != qid:
            raise ValueError(f"{qid}: could not resolve train gold or legal pool")
        legal = [str(relation) for relation in pool["legal_relations"]]
        excluded = set(map(str, pool.get("excluded_train_relations", [])))
        if (matched not in excluded or set(legal) != set(vocabulary) - excluded
                or gold in legal or matched in legal):
            raise ValueError(f"{qid}: TF-CL legal pool does not match train-known filtering")
        row, audit = target_frequency_matched_bank_row(
            question_id=qid,
            positive_relation=gold,
            matched_train_relation=matched,
            legal_pool=legal,
            frequencies=frequencies,
            seed=seed,
            k=K,
            rho=RHO,
            tau_f=tau_f,
        )
        if set(row["negative_relations"]) & excluded:
            raise ValueError(f"{qid}: TF-CL admitted a train-known relation")
        bank[qid] = row
        audits.append(audit)
    if set(bank) != eligibility or len(bank) != 3109:
        raise ValueError("TF-CL bank must cover the exact 3,109 eligible train questions")
    validate_tf_cl_manifest(bank, k=K)
    bank_path = output / "tf_cl_k9.jsonl"
    audit_path = output / "pool_audit.jsonl"
    write_jsonl(bank_path, bank.values())
    write_jsonl(audit_path, audits)
    prompt_audit = {
        "total_train_qa": len(texts),
        "eligible_relation_qa": len(eligibility),
        "prompt_candidate_count_histogram": {str(k): v for k, v in sorted(prompt_counts.items())},
        "eligible_prompts_with_exactly_nine_distractors": sum(
            len(parse_listed_relations(qid_to_text[qid].split("<answer>", 1)[0])) == 9
            for qid in eligibility
        ),
        "eligible_prompts_with_ten_options": sum(
            len(parse_listed_relations(qid_to_text[qid].split("<answer>", 1)[0])) == 10
            for qid in eligibility
        ),
        "in_prompt_9_trainable": False,
        "reason": "source GRIP training QA prompts contain no embedded candidate distractor list",
    }
    write_json(output / "in_prompt_audit.json", prompt_audit)
    metadata = {
        "source": "train_only_target_frequency_matched_uniform_floor",
        "requested_k": K,
        "rows_written": len(bank),
        "rows_failed": 0,
        "split": "train",
        "filter_splits": ["train"],
        "parameters": {"rho": RHO, "tau_f": tau_f, "seed": seed},
        "uses_teacher_scores": False,
        "uses_structural_profiles": False,
        "candidate_score_cache_opened": False,
        "task_sha256": sha256(inputs / "task.json"),
        "train_sha256": sha256(inputs / "raw/train.txt"),
        "relation_mapping_sha256": sha256(inputs / "raw/rel2text.json"),
        "bank_sha256": sha256(bank_path),
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
    }
    write_json(output / "metadata.json", metadata)
    write_json(output / "preparation_audit.json", {
        "status": "pass", "n_qa": len(texts), "eligible_qa": len(bank),
        "k": K, "seed": seed, "tau_f": tau_f, "rho": RHO,
        "train_only": True, "eligible_ids_exact": set(bank) == eligibility,
        "all_negative_relations_train_known_absent": True,
        "teacher_scores_read": False, "in_prompt_audit": prompt_audit,
    })
    return metadata


def stable_seed(seed: int, qid: str) -> int:
    return int.from_bytes(hashlib.sha256(f"coarse-m30-v1::{seed}::{qid}".encode()).digest()[:8], "big")


def weighted_sample_without_replacement(relations: list[str], weights: dict[str, float], *, k: int, seed: int) -> list[str]:
    remaining = list(relations)
    selected = []
    rng = random.Random(seed)
    while remaining and len(selected) < k:
        total = sum(weights[r] for r in remaining)
        if total <= 0:
            raise ValueError("coarse sampler has no positive remaining probability mass")
        ticket = rng.random() * total
        cumulative = 0.0
        chosen = remaining[-1]
        for relation in remaining:
            cumulative += weights[relation]
            if ticket < cumulative:
                chosen = relation
                break
        selected.append(chosen)
        remaining.remove(chosen)
    if len(selected) != k:
        raise ValueError("coarse sampler legal-pool shortfall")
    return selected


def prepare_coarse(*, seed: int, top_m: int, output: Path) -> dict:
    inputs, task, texts, qids, eligibility, pools, vocabulary, frequencies, alias = load_common()
    raw = inputs / "raw"
    profiles = load_train_relation_profiles(raw, relation_text_file=raw / "rel2text.json")
    wiring = read_json(SOURCE_RUN / "bank/wiring.json")
    score_path = Path(wiring["source_scores"])
    if sha256(score_path) != wiring["source_scores_sha256"]:
        raise ValueError("frozen GRIP score cache hash does not match the original wiring record")
    expected_groups = set(eligibility)
    bank = {}
    audits = []
    cache_rows = 0
    output.mkdir(parents=True, exist_ok=True)
    bank_path = output / "coarse_m30_k9.jsonl"
    with bank_path.open("w", encoding="utf-8") as bank_stream:
        for group in score_groups(score_path):
            if not group:
                continue
            cache_rows += len(group)
            qid = str(group[0].get("qa_id") or "")
            if qid not in expected_groups or qid in bank:
                raise ValueError(f"unexpected or duplicate candidate score group {qid!r}")
            pool = pools[qid]
            legal = [str(r) for r in pool["legal_relations"]]
            known = set(map(str, pool.get("excluded_train_relations", [])))
            gold = str(group[0].get("matched_train_relation") or group[0].get("gold_relation") or "")
            positive = str(group[0].get("gold_relation") or gold)
            gold_rows = [row for row in group if bool(row.get("is_gold"))]
            if (len(gold_rows) != 1 or gold not in vocabulary
                    or set(legal) != set(vocabulary) - known - {gold}
                    or set(known) != set(pool.get("excluded_train_relations", []))):
                raise ValueError(f"{qid}: score rows disagree with the train-only legal pool")
            by_relation = {str(row.get("candidate_relation")): row for row in group}
            if len(by_relation) != len(group) or set(by_relation) != set(vocabulary):
                raise ValueError(f"{qid}: score group does not cover the train relation vocabulary")
            order_index = {relation: index for index, relation in enumerate(vocabulary)}
            coarse = sorted(
                legal,
                key=lambda relation: (
                    -relation_profile_similarity(profiles.get(gold), profiles.get(relation)),
                    order_index[relation],
                ),
            )[:top_m]
            if len(coarse) != top_m:
                raise ValueError(f"{qid}: legal pool is shorter than requested top M")
            # Only the selected top-M rows have their frozen GRIP violation fields accessed.
            top_details = {}
            utilities = []
            for relation in coarse:
                score_row = by_relation[relation]
                similarity = relation_profile_similarity(profiles.get(gold), profiles.get(relation))
                violation = score_violation(score_row, temperature=0.25)
                utility = similarity + violation
                utilities.append(utility)
                top_details[relation] = {
                    "relation": relation,
                    "structure_similarity": similarity,
                    "score_violation": violation,
                    "utility": utility,
                    "candidate_score": float(score_row.get("candidate_score", 0.0)),
                    "gold_score": float(score_row.get("gold_score", gold_rows[0].get("gold_score", 0.0))),
                    "score_gap": float(score_row.get("score_gap", 0.0)),
                    "candidate_rank_all": score_row.get("candidate_rank_all"),
                    "counterfactual_valid": True,
                    "counterfactual_operation": "replace_relation_on_observed_entity_pair",
                }
            scaled = np.asarray(utilities, dtype=np.float64) / 0.25
            scaled -= scaled.max()
            soft = np.exp(scaled)
            soft /= soft.sum()
            probabilities = {relation: RHO / len(legal) for relation in legal}
            for relation, value in zip(coarse, soft.tolist()):
                probabilities[relation] += (1.0 - RHO) * value
            selected_names = weighted_sample_without_replacement(
                legal, probabilities, k=K, seed=stable_seed(seed, qid)
            )
            selected = []
            for relation in selected_names:
                detail = dict(top_details.get(relation, {
                    "relation": relation,
                    "structure_similarity": None,
                    "score_violation": None,
                    "utility": None,
                    "candidate_score": None,
                    "gold_score": None,
                    "score_gap": None,
                    "candidate_rank_all": None,
                    "counterfactual_valid": True,
                    "counterfactual_operation": "replace_relation_on_observed_entity_pair",
                }))
                detail["sampling_probability"] = probabilities[relation]
                detail["selected_from_top_m"] = relation in top_details
                selected.append(detail)
            row = {
                "question_id": qid, "split": "train", "positive_relation": positive,
                "matched_train_relation": gold, "gold_relation": gold,
                "negative_relations": selected_names,
                "hard_negative_relations": selected_names,
                "uniform_negative_relations": [],
                "selected_negatives": selected,
                "negative_source": STRUCTURE_COUNTERFACTUAL_SOURCE,
                "selection_rule": "train-profile top-M then cached-GRIP violation softmax; uniform floor over full legal pool",
                "filter_splits": ["train"],
                "counterfactual_operation": "replace_relation_on_observed_entity_pair",
                "counterfactual_validation": "candidate_absent_from_train_known_pair",
                "k": K, "actual_k": K, "requested_k": K,
                "uniform_mix": RHO, "structure_weight": 1.0,
                "violation_weight": 1.0, "sampling_temperature": 0.25,
                "seed": seed, "coarse_top_m": top_m,
                "legal_pool_size": len(legal), "top_m_relations": coarse,
                "top_m_scored_relations": coarse,
                "uniform_floor_covers_full_legal_pool": True,
                "score_violation_used_for": [r for r in coarse],
            }
            bank[qid] = row
            bank_stream.write(json.dumps(row, ensure_ascii=False) + "\n")
            audits.append({
                "question_id": qid, "legal_pool_size": len(legal), "coarse_top_m": top_m,
                "coarse_relations": coarse,
                "selected_top_m_count": sum(relation in top_details for relation in selected_names),
                "score_cache_rows_scanned": len(group),
                "score_violation_values_used": top_m,
                "score_forward_budget_full": len(legal),
                "score_forward_budget_coarse": top_m,
                "uniform_floor_covers_full_legal_pool": True,
            })
            if len(bank) % 250 == 0:
                write_json(output / "heartbeat.json", {
                    "status": "running", "questions": len(bank),
                    "expected": len(expected_groups),
                })
    if set(bank) != expected_groups or len(bank) != 3109:
        raise ValueError(f"coarse cache coverage mismatch: {len(bank)} groups")
    metadata = {
        "source": STRUCTURE_COUNTERFACTUAL_SOURCE,
        "requested_k": K,
        "rows_written": len(bank),
        "rows_failed": 0,
        "split": "train",
        "filter_splits": ["train"],
        "parameters": {
            "uniform_mix": RHO, "structure_weight": 1.0,
            "violation_weight": 1.0, "temperature": 0.25,
            "seed": seed, "coarse_top_m": top_m,
        },
        "source_scores": str(score_path),
        "source_scores_sha256": sha256(score_path),
        "score_groups": len(bank), "score_cache_rows_scanned": cache_rows,
        "score_violation_values_used": len(bank) * top_m,
        "full_vocabulary_score_rows": cache_rows,
        "estimated_score_forward_reduction_percent": 100.0 * (1.0 - len(bank) * top_m / cache_rows),
        "uniform_floor_covers_full_legal_pool": True,
        "candidate_score_cache_recomputed": False,
    }
    write_json(output / "metadata.json", metadata)
    write_jsonl(output / "sampling_audit.jsonl", audits)
    write_json(output / "preparation_audit.json", {
        "status": "pass", "n_qa": len(texts), "eligible_qa": len(bank),
        "k": K, "top_m": top_m, "seed": seed,
        "train_only": True, "score_cache_sha256": sha256(score_path),
        "score_cache_rows_scanned": cache_rows,
        "score_violation_values_used": len(bank) * top_m,
        "uniform_floor_covers_full_legal_pool": True,
        "source_scores_recomputed": False,
        "estimated_score_forward_reduction_percent": metadata["estimated_score_forward_reduction_percent"],
    })
    write_json(output / "heartbeat.json", {
        "status": "completed", "questions": len(bank), "expected": len(expected_groups),
    })
    return metadata


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("tf-cl", "coarse"))
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument("--tau-f", type=float, default=1.0)
    parser.add_argument("--top-m", type=int, default=30)
    args = parser.parse_args()
    if args.mode == "tf-cl":
        result = prepare_tf_cl(seed=args.seed, tau_f=args.tau_f, output=args.output_dir)
    else:
        if args.top_m < K:
            raise ValueError("top M must be at least K")
        result = prepare_coarse(seed=args.seed, top_m=args.top_m, output=args.output_dir)
    print(json.dumps(result, ensure_ascii=False, indent=2), flush=True)


if __name__ == "__main__":
    main()
