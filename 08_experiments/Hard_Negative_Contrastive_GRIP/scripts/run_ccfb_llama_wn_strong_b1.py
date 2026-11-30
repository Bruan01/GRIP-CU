#!/usr/bin/env python3
"""Run the loss-stopped Llama WN18RR B1 from the archived seed-2026 S1."""

import argparse
import fcntl
import json
import os
from pathlib import Path
import shutil

from analyze_ccfb_seed2026 import analyze
from ccfb_llama_runtime import FILES, MODEL_FOLDER, REVISION
from hard_negative_grip.task_file import load_graph_record
from run_ccfb_llama_queue import HNG, QUEUE, RUNS, hpo, stage_run, verification_rows
from run_ccfb_sprint import check_idle_gpu, option


REFERENCE = QUEUE / "wn18rr"
ROOT = RUNS / "ccfb_llama_wn_strong_b1_seed2026"
VALIDATION_COUNT = 3_034
TEST_COUNT = 3_134
MAX_EPOCHS = 5
STOP_LOSS = 0.15
PAPER_EM = 0.6326
SUMMARY_FILES = ("summary.json", "predictions_correct.jsonl")


def verify_hashes(files):
    for path, digest in files.items():
        if hpo.sha256(path) != digest:
            raise ValueError(f"Archived input changed: {path}")


def prepare():
    original = hpo.read_json(REFERENCE / "experiment_plan.json")
    if (original["dataset"], original["seed"], original["model_revision"]) != (
        "wn18rr", 2026, REVISION
    ):
        raise ValueError("Expected the archived Llama WN18RR seed-2026 run")
    receipts = {}
    for stage in ("s1", "b1", "test_b1", "test_soft_mix_1"):
        receipt = hpo.read_json(REFERENCE / "completed" / f"{stage}.json")
        if receipt["command"] != original["commands"][stage]:
            raise ValueError(f"Archived command changed: {stage}")
        verify_hashes(receipt["outputs"])
        receipts[stage] = receipt
    sources = {str(HNG / path): digest for path, digest in original["source_sha256"].items()}
    verify_hashes(sources)

    old_train = receipts["b1"]["command"]
    old_test = receipts["test_b1"]["command"]
    soft_test = receipts["test_soft_mix_1"]["command"]
    s1 = Path(old_train[old_train.index("--s1_adapter") + 1])
    tasks = old_train[old_train.index("--input_file") + 1]
    evaluation = old_train[old_train.index("--eval_file") + 1]
    raw_train = Path(old_train[old_train.index("--raw_dir") + 1]) / "train.txt"
    verify_hashes({
        tasks: original["inputs"]["task_sha256"],
        evaluation: original["inputs"]["eval_sha256"],
        raw_train: original["raw_train_sha256"],
    })
    cache = Path(old_train[old_train.index("--model_cache_dir") + 1]) / MODEL_FOLDER
    for name, (size, _) in FILES.items():
        if (cache / name).stat().st_size != size:
            raise ValueError(f"Incomplete cached model file: {name}")
    reference_meta = hpo.read_json(REFERENCE / "b1/b1/adapter/run_metadata.json")
    if (reference_meta["trainer_epoch"], reference_meta["qa_samples"],
        reference_meta["candidate_forwards"]) != (3.0, 19_782, 0):
        raise ValueError("Expected the original full three-epoch generation B1")
    steps_per_epoch = reference_meta["trainer_global_step"] // 3
    training = old_train
    for flag, value in (
        ("--output_dir", ROOT / "training"),
        ("--involve_qa_epochs", MAX_EPOCHS),
        ("--s2_min_epoch", 1),
        ("--s2_stop_loss_threshold", STOP_LOSS),
        ("--save_steps", steps_per_epoch),
        ("--save_total_limit", MAX_EPOCHS),
    ):
        training = option(training, flag, value)
    return {
        "training": training,
        "eval_template": old_test,
        "evaluation": evaluation,
        "s1": str(s1),
        "soft_test": soft_test[soft_test.index("--output_dir") + 1],
        "soft_adapter": soft_test[soft_test.index("--adapter_dir") + 1],
        "steps_per_epoch": steps_per_epoch,
        "sources": {**sources, str(Path(__file__).resolve()): hpo.sha256(__file__)},
        "selection_rule": "Highest official validation EM at completed epochs and the stop step. Ties use the earlier step.",
    }


def score(directory, split, ids):
    rows = verification_rows(directory, ids, split)
    observed = sum(row["official_correct"] for row in rows) / len(rows)
    reported = hpo.read_json(directory / "summary.json")[split]["official_em"]
    if abs(reported - observed) > 1e-12:
        raise ValueError(f"Recorded EM differs from predictions: {directory}")
    return reported


def evaluate(plan, name, adapter, directory, split, ids, lock):
    command = plan["eval_template"]
    for flag, value in (("--adapter_dir", adapter), ("--output_dir", directory), ("--splits", split)):
        command = option(command, flag, value)
    stage_run(ROOT, name, command, [directory / name for name in SUMMARY_FILES], lock)
    return score(directory, split, ids)


def run(plan, ids, lock):
    hpo.freeze_text(ROOT / "experiment_plan.json", json.dumps(plan, sort_keys=True, indent=2) + "\n")
    training = ROOT / "training"
    final = training / "b1"
    final_adapter = final / "adapter"
    stage_run(ROOT, "train_b1", plan["training"], [
        final_adapter / "adapter_model.safetensors",
        final_adapter / "run_metadata.json",
        *(final / name for name in SUMMARY_FILES),
    ], lock)
    meta = hpo.read_json(final_adapter / "run_metadata.json")
    step = meta["trainer_global_step"]
    stride = plan["steps_per_epoch"]
    if (meta["trainer_max_steps"] != MAX_EPOCHS * stride or not stride <= step <= MAX_EPOCHS * stride
        or meta["s2_stop_loss_threshold"] != STOP_LOSS or meta["s1_adapter"] != plan["s1"]
        or meta["candidate_forwards"] != 0 or meta["qa_samples"] != 19_782):
        raise ValueError("Completed training does not match the frozen B1 protocol")

    validation = []
    for checkpoint_step in range(stride, step, stride):
        name = f"checkpoint-{checkpoint_step}"
        adapter = training / "trainer_b1" / name
        output = ROOT / "validation" / name
        value = evaluate(plan, f"validation_{checkpoint_step}", adapter, output, "validation",
                         ids["validation"], lock)
        validation.append((checkpoint_step, adapter, value))
    validation.append((step, final_adapter, score(final, "validation", ids["validation"])))
    best_step, adapter, best_em = max(validation, key=lambda row: (row[2], -row[0]))
    selection = {
        "step": best_step, "validation_em": best_em, "adapter": str(adapter),
        "adapter_sha256": hpo.sha256(adapter / "adapter_model.safetensors"),
        "candidates": {str(saved_step): value for saved_step, _, value in validation},
    }
    hpo.freeze_text(ROOT / "selection.json", json.dumps(selection, indent=2) + "\n")
    test = ROOT / "test"
    test_em = evaluate(plan, "test", adapter, test, "test", ids["test"], lock)
    soft_test = Path(plan["soft_test"])
    soft_em = score(soft_test, "test", ids["test"])
    comparison = analyze("wn18rr", REFERENCE, Path(plan["evaluation"]), test, soft_test, TEST_COUNT,
                         (test_em, soft_em), (adapter, Path(plan["soft_adapter"])),
                         methods=("strong_b1", "soft_mix_1"))
    comparison.update(
        seed=2026, paper_llama_em=PAPER_EM, selection=selection, training=meta,
        old_b1_em=score(REFERENCE / "test/b1", "test", ids["test"]),
        comparison_protocol="Same S1 and evaluation. Strong B1 uses loss stopping and validation selection; Soft-Mix uses the archived fixed three epochs.",
    )
    hpo.write_json(ROOT / "comparison.json", comparison)
    print(f"Strong B1 test EM {test_em:.4%}; fixed-three-epoch Soft-Mix {soft_em:.4%}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dry-run", action="store_true", help="Verify inputs and print the training command")
    args = parser.parse_args()
    plan = prepare()
    questions = load_graph_record(Path(plan["evaluation"]))["recurrent_questions"]
    ids = {split: {q["question_id"] for q in questions if q["split"] == split}
           for split in ("validation", "test")}
    if (len(ids["validation"]), len(ids["test"])) != (VALIDATION_COUNT, TEST_COUNT):
        raise ValueError("WN18RR validation or test split changed")
    checkpoint = REFERENCE / "b1/trainer_b1/checkpoint-117"
    checkpoint_bytes = sum(file.stat().st_size for file in checkpoint.rglob("*") if file.is_file())
    planned_bytes = (MAX_EPOCHS + 1) * checkpoint_bytes
    free_bytes = shutil.disk_usage(RUNS).free
    if not ROOT.exists() and free_bytes < planned_bytes:
        raise RuntimeError("Insufficient free space for the epoch checkpoints and final adapter")
    print(f"Input verification complete. Free {free_bytes / 1024**3:.2f} GiB, "
          f"estimated output up to {planned_bytes / 1024**3:.2f} GiB", flush=True)
    if args.dry_run:
        print(json.dumps(plan["training"], indent=2), flush=True)
        return
    if not os.environ.get("TMUX"):
        raise RuntimeError("Launch this run in tmux")
    with (RUNS / "ccfb_gpu.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        check_idle_gpu()
        ROOT.mkdir(parents=True, exist_ok=True)
        run(plan, ids, lock)


if __name__ == "__main__":
    main()
