#!/usr/bin/env python3
"""CPU-only support audit for a per-query frequency x frozen-B1 difficulty control."""
from __future__ import annotations

from collections import Counter, defaultdict
from pathlib import Path
import hashlib
import json
import math


ROOT = Path(__file__).resolve().parents[3]
FB = ROOT / "08_experiments/Hard_Negative_Contrastive_GRIP/results/hpo/stage2_three_dataset_20261030/fb15k237_2/assets"
SCORES = FB / "b1_train_scores/candidate_scores.jsonl"
SCORE_META = FB / "b1_train_scores/metadata.json"
SCORE_STATS = FB / "b1_train_scores/run_stats.json"
BANK = FB / "k9/counterfactual_bank.jsonl"
PROFILES = FB / "k9/relation_profiles.json"
SAMPLER_AUDIT = FB / "k9/sampler_audit.jsonl"
OUT = ROOT / "11_paper/artifacts/review_followup_20261126/frequency_difficulty_support_preflight.json"


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def read_jsonl(path: Path):
    with path.open(encoding="utf-8") as stream:
        for line in stream:
            if line.strip():
                yield json.loads(line)


def difficulty_bins(gaps: dict[str, float], n_bins: int) -> dict[str, int]:
    """Per-query score-gap quantiles; equal score gaps stay in one bin."""
    ordered = sorted((float(gap), relation) for relation, gap in gaps.items())
    result: dict[str, int] = {}
    start = 0
    n = len(ordered)
    while start < n:
        end = start + 1
        while end < n and ordered[end][0] == ordered[start][0]:
            end += 1
        midrank = (start + end) / 2
        bucket = min(n_bins - 1, int(midrank * n_bins / n))
        for _, relation in ordered[start:end]:
            result[relation] = bucket
        start = end
    return result


def summarize_support(
    selected_by_query: dict[str, list[str]],
    cells_by_query: dict[str, dict[str, tuple[int, int]]],
    pool_by_query: dict[str, dict[tuple[int, int], list[str]]],
) -> dict:
    total_slots = 0
    max_novel_slots = 0
    slots_with_any_alternative = 0
    complete_disjoint_queries = 0
    queries_with_no_novel_slot = 0
    selected_bucket_count = 0
    singleton_selected_bucket_count = 0
    min_pool_minus_selected = None

    for qid, selected in selected_by_query.items():
        counts = Counter(cells_by_query[qid][relation] for relation in selected)
        total_slots += len(selected)
        all_disjoint = True
        query_capacity = 0
        query_any_alternative = False
        for cell, m in counts.items():
            n = len(pool_by_query[qid][cell])
            remainder = n - m
            min_pool_minus_selected = remainder if min_pool_minus_selected is None else min(min_pool_minus_selected, remainder)
            selected_bucket_count += 1
            if remainder <= 0:
                singleton_selected_bucket_count += 1
                all_disjoint = False
            else:
                query_any_alternative = True
                slots_with_any_alternative += m
            capacity = min(m, max(0, remainder))
            query_capacity += capacity
            if remainder < m:
                all_disjoint = False
        max_novel_slots += query_capacity
        if all_disjoint:
            complete_disjoint_queries += 1
        if not query_any_alternative:
            queries_with_no_novel_slot += 1

    return {
        "queries": len(selected_by_query),
        "full_slots": total_slots,
        "max_distinct_identity_replacements": max_novel_slots,
        "max_replacement_fraction": max_novel_slots / total_slots if total_slots else 0.0,
        "slots_in_buckets_with_at_least_one_alternative": slots_with_any_alternative,
        "fraction_of_slots_with_at_least_one_alternative": slots_with_any_alternative / total_slots if total_slots else 0.0,
        "queries_allowing_a_fully_disjoint_control": complete_disjoint_queries,
        "fraction_queries_fully_disjoint": complete_disjoint_queries / len(selected_by_query) if selected_by_query else 0.0,
        "queries_with_no_novel_identity": queries_with_no_novel_slot,
        "selected_joint_buckets": selected_bucket_count,
        "selected_buckets_without_alternative": singleton_selected_bucket_count,
        "min_pool_minus_full_count_in_selected_bucket": min_pool_minus_selected,
    }


def main() -> None:
    metadata = json.loads(SCORE_META.read_text(encoding="utf-8"))
    run_stats = json.loads(SCORE_STATS.read_text(encoding="utf-8"))
    profiles = json.loads(PROFILES.read_text(encoding="utf-8"))

    score_by_query: dict[str, dict[str, float]] = defaultdict(dict)
    score_candidate_counts: Counter[str] = Counter()
    score_rows = 0
    score_digest = hashlib.sha256()
    with SCORES.open("rb") as stream:
        for raw in stream:
            if not raw.strip():
                continue
            score_digest.update(raw)
            row = json.loads(raw)
            score_rows += 1
            if row.get("split") != "train":
                raise ValueError(f"non-train score row: {row.get('qa_id')}")
            score_candidate_counts[row["qa_id"]] += 1
            if row.get("is_valid_negative"):
                qid = row["qa_id"]
                relation = row["candidate_relation"]
                if relation in score_by_query[qid]:
                    raise ValueError(f"duplicate score candidate: {qid} / {relation}")
                score_by_query[qid][relation] = float(row["score_gap"])

    full_rows = list(read_jsonl(BANK))
    audit_rows = {row["question_id"]: row for row in read_jsonl(SAMPLER_AUDIT)}
    selected_by_query: dict[str, list[str]] = {}
    for row in full_rows:
        qid = row["question_id"]
        selected = [item["relation"] for item in row["selected_negatives"]]
        if len(selected) != 9 or len(set(selected)) != 9:
            raise ValueError(f"Full K=9 mismatch for {qid}: {len(selected)}")
        selected_by_query[qid] = selected

    score_ids = set(score_by_query)
    bank_ids = set(selected_by_query)
    if score_ids != bank_ids:
        raise ValueError(f"score/bank QA mismatch: scores={len(score_ids)}, bank={len(bank_ids)}")
    if set(audit_rows) != bank_ids:
        raise ValueError("sampler audit QA ids do not match the Full bank")
    if any(score_candidate_counts[qid] != metadata["relation_vocab_size"] for qid in bank_ids):
        raise ValueError("not every listed training QA has a complete relation-vocabulary score row")
    if any(len(score_by_query[qid]) != int(audit_rows[qid]["pool_size"]) for qid in bank_ids):
        raise ValueError("train-only valid-negative count does not match the saved sampler audit")
    if any(int(audit_rows[qid]["selected_k"]) != 9 for qid in bank_ids):
        raise ValueError("saved sampler audit is not K=9")

    difficulty_by_query = {
        qid: difficulty_bins(gaps, n_bins=5)
        for qid, gaps in score_by_query.items()
    }

    variants = {}
    for frequency_rule in ("floor_log2_edge_count", "floor_log4_edge_count_preset_coarsening"):
        cells_by_query: dict[str, dict[str, tuple[int, int]]] = {}
        pool_by_query: dict[str, dict[tuple[int, int], list[str]]] = {}
        frequency_bin_sizes = Counter()
        for qid, gaps in score_by_query.items():
            cells: dict[str, tuple[int, int]] = {}
            pools: dict[tuple[int, int], list[str]] = defaultdict(list)
            for relation in gaps:
                edge_count = int(profiles[relation]["edge_count"])
                if edge_count < 1:
                    raise ValueError(f"invalid training edge count for {relation}: {edge_count}")
                log2_bin = int(math.floor(math.log2(edge_count)))
                freq_bin = log2_bin if frequency_rule == "floor_log2_edge_count" else log2_bin // 2
                cell = (freq_bin, difficulty_by_query[qid][relation])
                cells[relation] = cell
                pools[cell].append(relation)
                frequency_bin_sizes[freq_bin] += 1
            cells_by_query[qid] = cells
            pool_by_query[qid] = pools
            missing = set(selected_by_query[qid]) - set(cells)
            if missing:
                raise ValueError(f"Full candidates absent from valid score pool: {qid}: {sorted(missing)}")
        variants[frequency_rule] = summarize_support(selected_by_query, cells_by_query, pool_by_query)
        variants[frequency_rule]["frequency_bin_candidate_counts_across_queries"] = {
            str(key): value for key, value in sorted(frequency_bin_sizes.items())
        }

    coarse = variants["floor_log4_edge_count_preset_coarsening"]
    threshold = 0.95
    result = {
        "status": "PASS" if coarse["max_replacement_fraction"] >= threshold else "BLOCKED_SUPPORT_GAP",
        "claim_question": "Does the Full candidate identity assignment help beyond preserving each training query's joint relation-frequency and frozen-Qwen-B1 difficulty composition?",
        "design": {
            "frequency_bin_primary": "floor(log2(train_edge_count)); preset coarsening merges adjacent log2 bins as floor(log4(train_edge_count))",
            "difficulty_bin": "five per-query quantile bins of frozen Qwen-B1 score_gap over all train-filtered valid non-gold relations; equal gaps remain together",
            "sampling_unit": "Full K=9 candidate slots per listed training QA, randomized without replacement inside each same-query joint bin",
            "pool_filter": "train-only known-positive filter, matching the existing Full bank; no validation/test labels read",
            "minimum_support_threshold": threshold,
            "max_new_identity_rule": "within each query/joint bin, maximum number of Full identities replaceable by distinct non-Full valid relations is min(m, N-m), where m is Full count and N is eligible pool size",
            "training_qa_contract": {"all_train_queries": 12136, "listed_candidate_supervision_queries": len(full_rows), "k": 9},
        },
        "source_assets": {
            "scores": str(SCORES.relative_to(ROOT)),
            "score_rows": score_rows,
            "score_sha256": score_digest.hexdigest(),
            "total_scored_relations_per_query": metadata["relation_vocab_size"],
            "valid_negative_candidates_per_query": {
                "min": min(map(len, score_by_query.values())),
                "median": sorted(map(len, score_by_query.values()))[len(score_by_query) // 2],
                "max": max(map(len, score_by_query.values())),
                "queries_with_fewer_than_vocab_minus_gold": sum(
                    len(relations) < metadata["relation_vocab_size"] - 1
                    for relations in score_by_query.values()
                ),
            },
            "score_meta": metadata,
            "score_run_stats": run_stats,
            "full_bank": str(BANK.relative_to(ROOT)),
            "full_bank_sha256": sha256(BANK),
            "sampler_audit": str(SAMPLER_AUDIT.relative_to(ROOT)),
            "sampler_audit_sha256": sha256(SAMPLER_AUDIT),
            "relation_profiles": str(PROFILES.relative_to(ROOT)),
            "relation_profiles_sha256": sha256(PROFILES),
        },
        "support_by_frequency_rule": variants,
        "decision": (
            "Proceed with the preset coarsened joint match; do not retune bins against test outcomes."
            if coarse["max_replacement_fraction"] >= threshold
            else "Do not train this control yet; report the support gap and redesign only on training-side evidence."
        ),
    }
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({
        "status": result["status"],
        "score_rows": score_rows,
        "full_bank_rows": len(full_rows),
        "strict_log2": variants["floor_log2_edge_count"]["max_replacement_fraction"],
        "coarsened_log4": coarse["max_replacement_fraction"],
        "coarsened_fully_disjoint_queries": coarse["fraction_queries_fully_disjoint"],
        "output": str(OUT),
    }, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
