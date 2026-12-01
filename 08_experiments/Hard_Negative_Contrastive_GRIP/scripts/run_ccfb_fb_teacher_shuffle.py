#!/usr/bin/env python3
"""Run the Qwen FB15k-237 Soft-Mix control with permuted teacher scores."""

import argparse
import fcntl
import json
import os
from pathlib import Path
import random
import shutil

from analyze_ccfb_seed2026 import analyze
from hard_negative_grip.confusion_analysis import iter_qa_groups_from_scores
from hard_negative_grip.score_hard import merge_negative_sources
from hard_negative_grip.shared_pool_samplers import (
    pool_relations,
    sample_random_k,
    sample_soft_mix,
    shared_valid_pool,
    verify_listed_manifest_wiring,
)
from run_ccfb_llama_queue import HNG, RUNS, hpo, stage_run
from run_ccfb_sprint import check_idle_gpu, option
from run_ccfb_top9 import FB, argument, manifest_rows


ROOT = RUNS / "ccfb_fb_teacher_shuffle_seed2026"
TOP9 = RUNS / "ccfb_top9_seed2026/fb15k237"
PLAN = ROOT / "experiment_plan.json"
MANIFEST = ROOT / "negatives.jsonl"
TRAIN_QA = 19_845
LISTED_QA = 3_021
TEST_QA = 10_000
TRAIN_STEPS = 117
SHUFFLE_SEED = 20261201
METHOD = "teacher_shuffled"
SUMMARY_FILES = ("summary.json", "predictions_correct.jsonl")


def check_hashes(files):
    for path, expected in files.items():
        if hpo.sha256(path) != expected:
            raise ValueError(f"Frozen input changed: {path}")


def freeze_control(scores, policy, source_manifest):
    original = manifest_rows(source_manifest)
    original_rng = random.Random(policy["seed"])
    alternative_rng = random.Random()
    shuffle_rng = random.Random(SHUFFLE_SEED)
    options = {
        "k_uniform": policy["k_uniform"], "k_soft": policy["k_soft"],
        "rho": policy["soft_rho"], "soft_pool_k": policy["soft_pool_k"],
    }
    if (policy["seed"], policy["k_fixed"], options["k_uniform"], options["k_soft"],
        options["soft_pool_k"], options["rho"]) != (2026, 9, 6, 3, 9, 0.33):
        raise ValueError("Unexpected original Soft-Mix sampling policy")

    shuffled = {}
    changed = overlap = 0
    original_mass = shuffled_mass = 0.0
    for group in iter_qa_groups_from_scores(scores):
        question_id = str(group[0]["qa_id"])
        reference = original[question_id]
        pool = shared_valid_pool(group)

        # The historical freeze draws the random control before drawing Soft-Mix.
        sample_random_k(pool, policy["k_fixed"], original_rng)
        alternative_rng.setstate(original_rng.getstate())
        uniform, guided = sample_soft_mix(pool, rng=original_rng, **options)
        uniform_names, guided_names = pool_relations(uniform), pool_relations(guided)
        if (question_id in shuffled or uniform_names != reference["uniform_negative_relations"]
            or guided_names != reference["hard_negative_relations"]
            or reference["lambda_candidate"] != 1.0
            or (len(uniform_names), len(guided_names)) != (6, 3)):
            raise ValueError(f"Original sampler replay differs at {question_id}")

        fixed = set(uniform_names)
        remaining = [row for row in pool if row["candidate_relation"] not in fixed]
        scores_and_masses = [(row["candidate_score"], row["negative_mass"]) for row in remaining]
        shuffle_rng.shuffle(scores_and_masses)
        replacements = {
            row["candidate_relation"]: {**row, "candidate_score": score, "negative_mass": mass}
            for row, (score, mass) in zip(remaining, scores_and_masses, strict=True)
        }
        permuted_pool = [replacements.get(row["candidate_relation"], row) for row in pool]
        new_uniform, new_guided = sample_soft_mix(permuted_pool, rng=alternative_rng, **options)
        selected = pool_relations(new_guided)
        negatives = merge_negative_sources(selected, uniform_names)
        if (pool_relations(new_uniform) != uniform_names or len(selected) != 3 or len(negatives) != 9
            or reference["positive_relation"] in negatives):
            raise ValueError(f"Negative budget or uniform draw changed at {question_id}")

        masses = {row["candidate_relation"]: float(row["negative_mass"]) for row in pool}
        changed += set(selected) != set(guided_names)
        overlap += len(set(selected) & set(guided_names))
        original_mass += sum(masses[relation] for relation in reference["negative_relations"])
        covered_mass = sum(masses[relation] for relation in negatives)
        shuffled_mass += covered_mass
        shuffled[question_id] = {
            **reference,
            "variant": METHOD,
            "negative_source": "shared_valid_pool_teacher_shuffled",
            "selection_rule": "fixed_uniform_then_permute_remaining_teacher_score_mass_pairs",
            "teacher_shuffle_seed": SHUFFLE_SEED,
            "hard_negative_relations": selected,
            "negative_relations": negatives,
            "covered_negative_mass": covered_mass,
        }

    if len(shuffled) != LISTED_QA or set(shuffled) != set(original) or not changed:
        raise ValueError("Unexpected QA set or unchanged guided negatives")
    hpo.freeze_text(MANIFEST, "".join(
        json.dumps(shuffled[question_id], ensure_ascii=False) + "\n" for question_id in original
    ))
    return {
        "n_listed": len(shuffled), "guided_sets_changed": changed,
        "mean_guided_overlap": overlap / len(shuffled),
        "mean_original_teacher_mass": original_mass / len(shuffled),
        "mean_shuffled_teacher_mass_under_original_scores": shuffled_mass / len(shuffled),
        "shuffle_seed": SHUFFLE_SEED,
    }


def prepare():
    reference = hpo.read_json(FB / "experiment_plan.json")
    receipts = {
        stage: hpo.read_json(FB / "completed" / f"{stage}.json")
        for stage in ("tasks", "s1", "score", "soft_mix_1", "test_soft_mix_1")
    }
    frozen_inputs = {path: sha for receipt in receipts.values() for path, sha in receipt["outputs"].items()}
    frozen_inputs.update(hpo.read_json(TOP9 / "test_complete.json"))
    check_hashes(frozen_inputs)
    training = receipts["soft_mix_1"]["command"]
    test = receipts["test_soft_mix_1"]["command"]
    if training != reference["training_commands"]["soft_mix_1"]:
        raise ValueError("Reference training command changed")
    for flag, value in {
        "--model_name": "qwen-7b", "--stage": "listed", "--involve_qa_epochs": "3",
        "--lambda_candidate": "1", "--seed": "2026", "--s2_optimizer": "inherit_s1",
        "--eval_splits": "validation",
    }.items():
        if argument(training, flag) != value:
            raise ValueError(f"Unexpected reference setting: {flag}")
    if argument(test, "--splits") != "test" or argument(test, "--decode") != "generate":
        raise ValueError("Expected archived free-generation test command")
    evaluation = Path(argument(training, "--eval_file"))
    if Path(argument(test, "--eval_file")) != evaluation:
        raise ValueError("Training and test evaluation files differ")
    sampler_source = HNG / "src/hard_negative_grip/shared_pool_samplers.py"
    # The sampler has newer manifest validation. Check its behavior by
    # replaying the original negative lists, then pin its current bytes.
    train_sources = {
        path: sha for path, sha in reference["sources"].items()
        if Path(path) != sampler_source
        and (Path(path).is_relative_to(HNG / "src") or path in (training[1], test[1]))
    }
    check_hashes(train_sources)

    source_manifest = Path(argument(training, "--score_hard_manifest"))
    scores = FB / "confusion/candidate_scores.jsonl"
    metadata = hpo.read_json(FB / "confusion/metadata.json")
    policy_path = FB / "sampler_seed2026/policy.json"
    policy = hpo.read_json(policy_path)
    task = Path(argument(training, "--input_file"))
    if (metadata["filter_splits"] != ["train"] or metadata["split"] != "train"
        or Path(metadata["dataset"]) != task or metadata["number_of_qa"] != LISTED_QA
        or policy["source_scores_sha256"] != frozen_inputs[str(scores)]):
        raise ValueError("Teacher scores do not identify the original training-only candidate pool")
    statistics = freeze_control(scores, policy, source_manifest)
    raw = Path(argument(training, "--raw_dir"))
    relations = Path(argument(training, "--relation_text_file"))
    wiring = verify_listed_manifest_wiring(
        task_path=task, manifest_paths={"soft_mix": MANIFEST}, raw_dir=raw,
        expected_n=TRAIN_QA, expected_listed=LISTED_QA, relation_text_file=relations,
    )["variants"]["soft_mix"]
    if (wiring["k_min"], wiring["k_max"], wiring["lambda_min"], wiring["lambda_max"]) != (9, 9, 1.0, 1.0):
        raise ValueError("Shuffled manifest changed training candidate counts or weights")

    original_adapter = Path(argument(test, "--adapter_dir"))
    original_test = Path(argument(test, "--output_dir"))
    s1 = Path(argument(training, "--s1_adapter"))
    weights_bytes = (original_adapter / "adapter_model.safetensors").stat().st_size
    optimizer_bytes = (s1 / "s1_optimizer.pt").stat().st_size
    disk_bytes = 2 * (weights_bytes + optimizer_bytes) + 512 * 1024**2
    train = option(training, "--output_dir", ROOT / "training")
    train = option(train, "--score_hard_manifest", MANIFEST)
    train = option(train, "--save_total_limit", 1)
    adapter = ROOT / "training/listed/adapter"
    new_test = option(option(test, "--adapter_dir", adapter), "--output_dir", ROOT / "test")
    added = [
        source_manifest, MANIFEST, policy_path, evaluation, raw / "train.txt", relations,
        s1 / "adapter_config.json", original_test / "predictions_correct.jsonl",
        sampler_source, Path(__file__).resolve(),
    ]
    hpo.freeze_text(PLAN, json.dumps({
        "train": train, "test": new_test, "evaluation": str(evaluation), "statistics": statistics,
        "original_adapter": str(original_adapter), "original_test": str(original_test),
        "disk_bytes": disk_bytes,
        "inputs": {**frozen_inputs, **train_sources, **{str(path): hpo.sha256(path) for path in added}},
    }, ensure_ascii=False, indent=2) + "\n")
    print(json.dumps(statistics, indent=2), flush=True)


def train_and_evaluate(plan, lock):
    training = ROOT / "training"
    already_written = sum(path.stat().st_size for path in training.rglob("*") if path.is_file())
    available = shutil.disk_usage(ROOT).free
    needed = max(0, plan["disk_bytes"] - already_written)
    if available < needed:
        raise RuntimeError(f"Need {needed / 1024**3:.2f} GiB free, have {available / 1024**3:.2f} GiB")
    print(f"Free {available / 1024**3:.2f} GiB, estimated additional disk use up to {needed / 1024**3:.2f} GiB",
          flush=True)
    validation = training / "listed"
    adapter = validation / "adapter"
    stage_run(ROOT, "train", plan["train"], [
        adapter / "adapter_model.safetensors", adapter / "run_metadata.json",
        *(validation / name for name in SUMMARY_FILES),
    ], lock)
    meta = hpo.read_json(adapter / "run_metadata.json")
    if (meta["trainer_global_step"], meta["trainer_epoch"], meta["qa_samples"],
        meta["candidate_forwards"]) != (TRAIN_STEPS, 3.0, TRAIN_QA, 30 * LISTED_QA):
        raise ValueError("Shuffled run did not complete the matched Soft-Mix training budget")
    test = ROOT / "test"
    stage_run(ROOT, "test", plan["test"], [test / name for name in SUMMARY_FILES], lock)
    test_em = hpo.read_json(test / "summary.json")["test"]["official_em"]
    comparisons = {}
    for method, other_test, other_adapter in (
        ("soft_mix_1", Path(plan["original_test"]), Path(plan["original_adapter"])),
        ("top_k_hard", TOP9 / "test", TOP9 / "listed/adapter"),
    ):
        other_em = hpo.read_json(other_test / "summary.json")["test"]["official_em"]
        comparisons[method] = analyze(
            "fb15k237", FB, Path(plan["evaluation"]), test, other_test, TEST_QA,
            (test_em, other_em), (adapter, other_adapter), methods=(METHOD, method),
        )
    hpo.write_json(ROOT / "comparison.json", {
        "statistics": plan["statistics"], "training": meta,
        "validation_em": hpo.read_json(validation / "summary.json")["validation"]["official_em"],
        "test_em": test_em, "paired_comparisons": comparisons,
    })
    print(f"Teacher-shuffled test EM {test_em:.4%}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--prepare", action="store_true", help="Freeze and verify the control manifest on CPU")
    args = parser.parse_args()
    if args.prepare:
        prepare()
        return
    if not os.environ.get("TMUX"):
        raise RuntimeError("Launch this run in tmux")
    plan = hpo.read_json(PLAN)
    with (RUNS / "ccfb_gpu.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        check_idle_gpu()
        check_hashes(plan["inputs"])
        train_and_evaluate(plan, lock)


if __name__ == "__main__":
    main()
