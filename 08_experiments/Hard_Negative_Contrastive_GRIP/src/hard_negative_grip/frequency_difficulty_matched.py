"""Joint relation-frequency and frozen-B1 difficulty matched random negatives."""
from __future__ import annotations

from collections import Counter, defaultdict
import hashlib
import random

from .frequency_matched import frequency_bin
from .frozen_random import uniform_bank_row

SOURCE = "train_only_frequency_x_frozen_b1_difficulty_matched_random"
RULE = "preserve_per_query_full_joint_floor_log2_frequency_x_b1_score_gap_quintile_and_maximize_new_identities"
DIFFICULTY_RULE = "five_per_query_train_only_score_gap_quantiles_equal_gaps_together"


def _difficulty_bins(rows: list[dict], legal: set[str], n_bins: int = 5) -> dict[str, int]:
    gaps = sorted(
        (float(row["score_gap"]), str(row["candidate_relation"]))
        for row in rows if row.get("candidate_relation") in legal
    )
    if set(name for _, name in gaps) != legal or len(gaps) != len(legal):
        raise ValueError("B1 score gaps do not cover the full train-filtered legal pool")
    result: dict[str, int] = {}
    start, n = 0, len(gaps)
    while start < n:
        end = start + 1
        while end < n and gaps[end][0] == gaps[start][0]:
            end += 1
        bucket = min(n_bins - 1, int(((start + end) / 2) * n_bins / n))
        for _, relation in gaps[start:end]:
            result[relation] = bucket
        start = end
    return result


def joint_matched_bank_row(
    rows: list[dict], *, relation_order: list[str], known_relations: set[str],
    frequencies: dict[str, int], parent_row: dict, seed: int = 2026,
    k: int = 9, difficulty_bins: int = 5,
) -> tuple[dict, dict]:
    """Keep Full's per-question joint-bin quota and randomize identities maximally."""
    base, pool_audit = uniform_bank_row(
        rows, relation_order=relation_order, known_relations=known_relations,
        seed=seed, k=k,
    )
    qid = base["question_id"]
    parent = list(parent_row.get("negative_relations", []))
    legal = set(pool_audit["legal_relations"])
    if (
        parent_row.get("question_id") != qid or parent_row.get("split") != "train"
        or parent_row.get("positive_relation") != base["positive_relation"]
        or parent_row.get("matched_train_relation") != base["matched_train_relation"]
        or len(parent) != k or len(set(parent)) != k or not set(parent).issubset(legal)
    ):
        raise ValueError("parent Full identity/K/train-filtered legality mismatch")
    if set(frequencies) != set(relation_order):
        raise ValueError("train-frequency vocabulary mismatch")

    difficulty = _difficulty_bins(rows, legal, n_bins=difficulty_bins)
    joint = {
        name: (frequency_bin(int(frequencies[name])), difficulty[name])
        for name in legal
    }
    pools: dict[tuple[int, int], list[str]] = defaultdict(list)
    for name in sorted(legal):
        pools[joint[name]].append(name)
    parent_counts = Counter(joint[name] for name in parent)
    digest = hashlib.sha256(f"freqdiff-v1::{seed}::{qid}".encode()).digest()
    row_seed = int.from_bytes(digest[:8], "big")
    rng = random.Random(row_seed)

    selected_details: list[dict] = []
    bucket_sizes: dict[str, int] = {}
    max_new = 0
    for bucket, quota in sorted(parent_counts.items()):
        full_ids = [name for name in parent if joint[name] == bucket]
        pool_ids = pools[bucket]
        non_full = [name for name in pool_ids if name not in set(full_ids)]
        replacement_capacity = min(quota, len(non_full))
        if len(pool_ids) < quota:
            raise ValueError(f"{qid}: joint bucket cannot meet Full quota {bucket}")
        sampled_new = rng.sample(non_full, replacement_capacity)
        retained_full = rng.sample(full_ids, quota - replacement_capacity)
        max_new += replacement_capacity
        key = f"{bucket[0]}:{bucket[1]}"
        bucket_sizes[key] = len(pool_ids)
        for name in sampled_new + retained_full:
            selected_details.append({
                "relation": name,
                "train_edge_count": int(frequencies[name]),
                "frequency_bin": joint[name][0],
                "difficulty_bin": joint[name][1],
                "joint_bin": [joint[name][0], joint[name][1]],
                "score_gap": float(next(row["score_gap"] for row in rows
                                         if row.get("candidate_relation") == name)),
                "bucket_pool_size": len(pool_ids),
                "bucket_quota": quota,
                "train_known_absent": True,
                "is_parent_full_identity": name in set(parent),
            })
    rng.shuffle(selected_details)
    selected = [item["relation"] for item in selected_details]
    parent_hist = {f"{b[0]}:{b[1]}": n for b, n in sorted(parent_counts.items())}
    control_hist = Counter(f"{item['frequency_bin']}:{item['difficulty_bin']}" for item in selected_details)
    if dict(control_hist) != parent_hist or len(selected) != k or len(set(selected)) != k:
        raise ValueError("joint-bin quota or unique K invariant failed")

    base.update(
        negative_source=SOURCE,
        selection_rule=RULE,
        negative_relations=selected,
        hard_negative_relations=[],
        uniform_negative_relations=selected,
        selected_negatives=selected_details,
        parent_full_negative_relations=parent,
        parent_slot_joint_bins=[[joint[name][0], joint[name][1]] for name in parent],
        parent_joint_bin_quotas=parent_hist,
        control_joint_bin_quotas=dict(control_hist),
        legal_joint_bin_sizes=bucket_sizes,
        frequency_bin_rule="floor_log2_train_edge_count",
        difficulty_bin_rule=DIFFICULTY_RULE,
        frequency_difficulty_matching="exact_per_query_joint_bin_quotas",
        identity_replacement_rule="uniform_without_replacement_maximum_novel_identities_within_each_joint_bin",
        actual_new_identity_count=sum(name not in set(parent) for name in selected),
        maximum_new_identity_count=max_new,
        row_seed=row_seed,
    )
    audit = {
        "question_id": qid,
        "pool_size": len(legal),
        "pool_sha256": pool_audit["pool_sha256"],
        "parent_joint_bin_quotas": parent_hist,
        "control_joint_bin_quotas": dict(control_hist),
        "legal_joint_bin_sizes": bucket_sizes,
        "actual_new_identity_count": base["actual_new_identity_count"],
        "maximum_new_identity_count": max_new,
        "full_candidate_set_disjoint": not bool(set(selected) & set(parent)),
        "train_only": True,
    }
    validate_joint_manifest({qid: base}, k=k)
    return base, audit


def validate_joint_manifest(manifest: dict[str, dict], *, k: int = 9) -> None:
    if not manifest or k < 1:
        raise ValueError("joint frequency-difficulty control requires a nonempty bank and K>=1")
    for qid, row in manifest.items():
        negatives = row.get("negative_relations", [])
        details = row.get("selected_negatives", [])
        parent = row.get("parent_full_negative_relations", [])
        parent_bins = row.get("parent_slot_joint_bins", [])
        quotas = Counter(f"{int(b[0])}:{int(b[1])}" for b in parent_bins)
        selected_quotas = Counter(
            f"{int(item.get('frequency_bin', -1))}:{int(item.get('difficulty_bin', -1))}"
            for item in details
        )
        sizes = row.get("legal_joint_bin_sizes", {})
        if (
            row.get("question_id") != qid or row.get("split") != "train"
            or row.get("negative_source") != SOURCE or row.get("selection_rule") != RULE
            or row.get("filter_splits") != ["train"] or row.get("seed") is None
            or any(row.get(field) != k for field in ("k", "actual_k", "requested_k"))
            or len(negatives) != k or len(set(negatives)) != k or len(details) != k
            or len(parent) != k or len(set(parent)) != k or len(parent_bins) != k
            or row.get("hard_negative_relations") != []
            or row.get("uniform_negative_relations") != negatives
            or row.get("lambda_candidate") is not None
            or [item.get("relation") for item in details] != negatives
            or set(negatives) & set(row.get("excluded_train_relations", []))
            or row.get("positive_relation") in negatives
            or row.get("matched_train_relation") in negatives
            or row.get("frequency_bin_rule") != "floor_log2_train_edge_count"
            or row.get("difficulty_bin_rule") != DIFFICULTY_RULE
            or row.get("frequency_difficulty_matching") != "exact_per_query_joint_bin_quotas"
            or row.get("pool_size", 0) < k or not row.get("pool_sha256")
            or not row.get("parent_joint_bin_quotas")
            or row.get("parent_joint_bin_quotas") != row.get("control_joint_bin_quotas")
            or dict(quotas) != row.get("parent_joint_bin_quotas")
            or dict(selected_quotas) != row.get("parent_joint_bin_quotas")
        ):
            raise ValueError(f"{qid}: joint-frequency/difficulty identity/K/provenance mismatch")
        for item in details:
            freq = int(item.get("frequency_bin", -1))
            diff = int(item.get("difficulty_bin", -1))
            count = int(item.get("train_edge_count", 0))
            key = f"{freq}:{diff}"
            if (
                count < 1 or frequency_bin(count) != freq or not 0 <= diff < 5
                or item.get("joint_bin") != [freq, diff]
                or int(item.get("bucket_quota", 0)) != row["parent_joint_bin_quotas"][key]
                or int(item.get("bucket_pool_size", 0)) != int(sizes.get(key, -1))
                or int(item.get("bucket_pool_size", 0)) < int(item["bucket_quota"])
                or item.get("train_known_absent") is not True
                or not isinstance(item.get("score_gap"), (int, float))
                or not isinstance(item.get("is_parent_full_identity"), bool)
            ):
                raise ValueError(f"{qid}: invalid joint-bin candidate detail")
        expected_max = 0
        for key, quota in quotas.items():
            n = int(sizes.get(key, -1))
            if n < quota:
                raise ValueError(f"{qid}: illegal joint-bin quota shortfall")
            expected_max += min(quota, n - quota)
        actual_new = sum(name not in set(parent) for name in negatives)
        if (
            int(row.get("maximum_new_identity_count", -1)) != expected_max
            or int(row.get("actual_new_identity_count", -1)) != actual_new
            or actual_new != expected_max
        ):
            raise ValueError(f"{qid}: identity randomization did not attain maximum legal replacement")
