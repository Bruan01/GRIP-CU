"""Train-only target-frequency-matched negative sampling (TF-CL)."""
from __future__ import annotations

import hashlib
import math

import numpy as np

from .frozen_random import pool_digest

SOURCE = "train_only_target_frequency_matched_uniform_floor"
RULE = "rho_uniform_floor_plus_softmax_negative_log2_frequency_distance_without_replacement"


def target_frequency_matched_bank_row(
    *, question_id: str, positive_relation: str, matched_train_relation: str,
    legal_pool: list[str], frequencies: dict[str, int], seed: int = 2026,
    k: int = 9, rho: float = 1.0 / 3.0, tau_f: float = 1.0,
) -> tuple[dict, dict]:
    """Sample K legal negatives by train-count distance to the gold relation."""
    if not question_id or type(seed) is not int or type(k) is not int or k < 1:
        raise ValueError("invalid TF-CL question, seed, or K")
    if not 0.0 <= rho <= 1.0 or tau_f <= 0:
        raise ValueError("TF-CL requires rho in [0,1] and tau_f > 0")
    if matched_train_relation not in frequencies:
        raise ValueError("TF-CL gold relation is absent from train frequencies")
    if len(legal_pool) != len(set(legal_pool)) or len(legal_pool) < k:
        raise ValueError("TF-CL legal pool is duplicated or shorter than K")
    if any(relation not in frequencies for relation in legal_pool):
        raise ValueError("TF-CL legal pool contains a relation without train frequency")
    if any(type(value) is not int or value < 1 for value in frequencies.values()):
        raise ValueError("TF-CL frequencies must be positive train-edge counts")
    if matched_train_relation in legal_pool:
        raise ValueError("TF-CL legal pool contains its gold relation")

    ordered_pool = sorted(legal_pool)
    log_gold = math.log2(1.0 + frequencies[matched_train_relation])
    utilities = np.asarray(
        [-abs(math.log2(1.0 + frequencies[r]) - log_gold) for r in ordered_pool],
        dtype=np.float64,
    )
    scaled = (utilities - utilities.max()) / tau_f
    soft = np.exp(scaled)
    soft /= soft.sum()
    probabilities = rho / len(ordered_pool) + (1.0 - rho) * soft
    probabilities /= probabilities.sum()

    row_seed = int.from_bytes(
        hashlib.sha256(f"tfcl-v1::{seed}::{question_id}".encode("utf-8")).digest()[:8],
        "big",
    )
    rng = np.random.default_rng(row_seed)
    indexes = rng.choice(len(ordered_pool), size=k, replace=False, p=probabilities)
    selected = []
    for index in indexes.tolist():
        relation = ordered_pool[index]
        selected.append({
            "relation": relation,
            "train_edge_count": frequencies[relation],
            "gold_train_edge_count": frequencies[matched_train_relation],
            "log2_frequency_distance": abs(
                math.log2(1.0 + frequencies[relation]) - log_gold
            ),
            "utility": float(utilities[index]),
            "sampling_probability": float(probabilities[index]),
            "train_known_absent": True,
        })
    negatives = [item["relation"] for item in selected]
    row = {
        "question_id": question_id, "split": "train",
        "positive_relation": positive_relation,
        "matched_train_relation": matched_train_relation,
        "gold_relation": matched_train_relation,
        "negative_source": SOURCE, "selection_rule": RULE,
        "filter_splits": ["train"], "negative_relations": negatives,
        "hard_negative_relations": [], "uniform_negative_relations": negatives,
        "selected_negatives": selected, "k": k, "actual_k": k,
        "requested_k": k, "seed": seed, "row_seed": row_seed,
        "rho": rho, "tau_f": tau_f,
        "gold_train_edge_count": frequencies[matched_train_relation],
        "pool_size": len(ordered_pool), "pool_sha256": pool_digest(ordered_pool),
        "excluded_train_relations": [matched_train_relation],
        "uses_teacher_scores": False, "uses_structural_profiles": False,
        "uses_full_candidate_bank": False,
    }
    validate_tf_cl_manifest({question_id: row}, k=k)
    audit = {
        "question_id": question_id, "legal_relations": ordered_pool,
        "pool_size": len(ordered_pool), "pool_sha256": row["pool_sha256"],
        "excluded_train_relations": [matched_train_relation],
        "gold_train_edge_count": frequencies[matched_train_relation],
        "selected_negative_relations": negatives,
    }
    return row, audit


def validate_tf_cl_manifest(manifest: dict[str, dict], *, k: int = 9) -> None:
    if not manifest or type(k) is not int or k < 1:
        raise ValueError("TF-CL needs a nonempty bank and positive K")
    for qid, row in manifest.items():
        negatives = row.get("negative_relations", [])
        selected = row.get("selected_negatives", [])
        if (
            row.get("question_id") != qid or row.get("split") != "train"
            or row.get("negative_source") != SOURCE or row.get("selection_rule") != RULE
            or row.get("filter_splits") != ["train"] or type(row.get("seed")) is not int
            or any(row.get(name) != k for name in ("k", "actual_k", "requested_k"))
            or len(negatives) != k or len(set(negatives)) != k or len(selected) != k
            or [item.get("relation") for item in selected] != negatives
            or row.get("hard_negative_relations") != []
            or row.get("uniform_negative_relations") != negatives
            or row.get("pool_size", 0) < k or not row.get("pool_sha256")
            or type(row.get("gold_train_edge_count")) is not int
            or row["gold_train_edge_count"] < 1
            or not 0.0 <= float(row.get("rho", -1)) <= 1.0
            or float(row.get("tau_f", 0)) <= 0
            or row.get("uses_teacher_scores") is not False
            or row.get("uses_structural_profiles") is not False
            or row.get("uses_full_candidate_bank") is not False
            or row.get("positive_relation") in negatives
            or row.get("matched_train_relation") in negatives
            or set(negatives) & set(row.get("excluded_train_relations", []))
            or any(item.get("train_known_absent") is not True for item in selected)
            or any(item.get("train_edge_count", 0) < 1 for item in selected)
        ):
            raise ValueError(f"{qid}: TF-CL manifest identity/K/provenance mismatch")
