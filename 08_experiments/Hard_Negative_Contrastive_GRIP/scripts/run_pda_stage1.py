#!/usr/bin/env python3
"""Run the four fixed seed-2026 PDA screens on a frozen validation cohort."""

from __future__ import annotations

import argparse
import fcntl
import hashlib
import importlib.metadata
import json
import os
import random
import shutil
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

HNG = Path(__file__).resolve().parents[1]
ROOT = HNG.parents[1]
GRIP_EXP = ROOT / "13_base_method" / "grip-exp"
PILOT = HNG / "results" / "pda_pilot_20261209"
RAW = ROOT / "04_benchmark" / "data" / "fb15k237_2" / "raw"
VALID = ROOT / "04_benchmark" / "data" / "fb15k237_2" / "processed" / "processed_val.json"
MODEL_CACHE = Path("/mnt/e/GRIP-CU/model_cache")
PYTHON = Path("/home/kieran/miniconda3/envs/guardenv/bin/python")
VALIDATION_SEED = 20261209
VALIDATION_N = 10_000
STAGE1_STEPS = 32
BRANCH_WEIGHT = 0.5
BRANCH_TEMPERATURE = 1.0
SEQUENCE_WEIGHT = 0.11229873660012951
SEQUENCE_TEMPERATURE = 0.8863961214238169

BACKBONES = {
    "llama": {
        "model_name": "llama3-8b",
        "base_model": "/mnt/e/GRIP-CU/model_cache/meta-llama--Llama-3.1-8B-Instruct",
        "task": Path("/mnt/e/GRIP-CU/artifacts/llama_four_20261111/fb15k237_2/task.json"),
        "eligibility": Path("/mnt/e/GRIP-CU/artifacts/llama_four_20261111/fb15k237_2/eligibility.json"),
        "bank": Path("/mnt/e/GRIP-CU/artifacts/llama_four_20261111/fb15k237_2/bank/counterfactual_bank.jsonl"),
        "bank_metadata": Path("/mnt/e/GRIP-CU/artifacts/llama_four_20261111/fb15k237_2/bank/metadata.json"),
        "s1_adapter": Path("/mnt/e/GRIP-CU/artifacts/llama_four_20261111/fb15k237_2/s1/s1_adapter"),
        "s1_adapter_sha256": "cf409ab6a3c031a3d2a1fa9f8c50edc00f5567f811939d25aca36a1e915f26f2",
        "learning_rate": 0.000947622749310518,
        "weight_decay": 0.00008889902164812924,
    },
    "qwen": {
        "model_name": "qwen-7b",
        "base_model": "/mnt/e/GRIP-CU/model_cache/Qwen--Qwen2.5-7B-Instruct",
        "task": HNG / "results/hpo/nell_fb_guard_20261029/fb15k237_2/assets/grip_fb15k237_2_tasks_train_pair_repaired.json",
        "eligibility": HNG / "results/hpo/stage2_three_dataset_20261030/fb15k237_2/assets/relation_eligibility.json",
        "bank": HNG / "results/hpo/stage2_three_dataset_20261030/fb15k237_2/assets/k9/counterfactual_bank.jsonl",
        "bank_metadata": HNG / "results/hpo/stage2_three_dataset_20261030/fb15k237_2/assets/k9/metadata.json",
        "s1_adapter": HNG / "results/hpo/nell_fb_guard_20261029/fb15k237_2/b1/stage1_adapter",
        "s1_adapter_sha256": "abf0a81b197b10d15c567c0877345035092dd4c6123905149d61c37643407130",
        "learning_rate": 0.001,
        "weight_decay": 0.0001,
    },
}

ARMS = [
    ("llama", "PDA-Zero", 0.0),
    ("llama", "PDA-Joint", SEQUENCE_WEIGHT),
    ("qwen", "PDA-Zero", 0.0),
    ("qwen", "PDA-Joint", SEQUENCE_WEIGHT),
]

CODE_FILES = [
    HNG / "src/hard_negative_grip/losses.py",
    HNG / "src/hard_negative_grip/listed_training.py",
    HNG / "src/hard_negative_grip/task_file.py",
    HNG / "src/hard_negative_grip/official_lists.py",
    HNG / "src/hard_negative_grip/scoring.py",
    HNG / "src/hard_negative_grip/run_protection.py",
    HNG / "src/hard_negative_grip/training_budget.py",
    HNG / "src/hard_negative_grip/decode_io.py",
    HNG / "scripts/train_listed_contrastive.py",
    HNG / "scripts/evaluate_decoding_modes.py",
    HNG / "scripts/run_pda_stage1.py",
    HNG / "tests/test_prefix_divergence.py",
    GRIP_EXP / "constants.py",
    GRIP_EXP / "models/utils.py",
    GRIP_EXP / "evaluation/utils.py",
    GRIP_EXP / "grip/tasks/eval_tasks/grip_eval.py",
    GRIP_EXP / "grip/tasks/train_tasks/task_dataset.py",
    GRIP_EXP / "grip/tasks/train_tasks/gen_context.py",
    GRIP_EXP / "grip/training/candidate_scorer.py",
    GRIP_EXP / "grip/training/train.py",
]

_PILOT_LOCK_STREAM = None


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def atomic_json(path: Path, value: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + f".{os.getpid()}.tmp")
    temporary.write_text(
        json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    temporary.replace(path)


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def file_record(path: Path) -> dict:
    resolved = path.resolve()
    return {"path": str(resolved), "bytes": resolved.stat().st_size, "sha256": sha256(resolved)}


def adapter_files(adapter: Path) -> dict[str, dict]:
    names = ("adapter_config.json", "adapter_model.safetensors", "tokenizer_config.json", "tokenizer.json")
    result = {}
    for name in names:
        path = adapter / name
        if path.is_file():
            result[name] = file_record(path)
    if "adapter_model.safetensors" not in result:
        raise FileNotFoundError(f"adapter weights missing under {adapter}")
    return result


def base_model_record(model_dir: Path) -> dict:
    """Fingerprint the exact local weights and tokenizer used by training/eval."""
    required = (
        "config.json",
        "generation_config.json",
        "model.safetensors.index.json",
        "tokenizer.json",
        "tokenizer_config.json",
    )
    files = {name: file_record(model_dir / name) for name in required}
    shards = sorted(model_dir.glob("model-*.safetensors"))
    if not shards:
        raise FileNotFoundError(f"no local model shards under {model_dir}")
    files["weight_shards"] = [file_record(path) for path in shards]
    return {"path": str(model_dir.resolve()), "files": files}


def runtime_record() -> dict:
    packages = {}
    for name in ("torch", "transformers", "peft", "accelerate", "tokenizers"):
        try:
            packages[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            packages[name] = None
    return {"python": sys.version, "packages": packages}


def validation_cohort_bytes() -> tuple[bytes, list[int], dict]:
    payload = json.loads(VALID.read_text(encoding="utf-8"))
    source = payload[0] if isinstance(payload, list) else payload
    questions, answers = source.get("questions"), source.get("answers")
    if not isinstance(questions, list) or not isinstance(answers, list) or len(questions) != len(answers):
        raise ValueError("processed validation record has invalid questions/answers")
    if len(questions) < VALIDATION_N:
        raise ValueError(f"validation has {len(questions)} rows, expected at least {VALIDATION_N}")
    indexes = sorted(random.Random(VALIDATION_SEED).sample(range(len(questions)), VALIDATION_N))
    cohort = dict(source)
    cohort["id"] = "fb15k237_2_validation_seed20261209_n10000"
    cohort["split"] = "validation"
    cohort["questions"] = [questions[index] for index in indexes]
    cohort["answers"] = [answers[index] for index in indexes]
    encoded = (json.dumps(cohort, ensure_ascii=False, separators=(",", ":")) + "\n").encode("utf-8")
    return encoded, indexes, cohort


def validation_source_record() -> dict:
    payload = json.loads(VALID.read_text(encoding="utf-8"))
    return payload[0] if isinstance(payload, list) else payload


def build_contract(eval_bytes: bytes, indexes: list[int]) -> dict:
    source_records = {
        "validation_source": file_record(VALID),
        "raw_train": file_record(RAW / "train.txt"),
        "relation_text": file_record(RAW / "rel2text.json"),
    }
    backbones = {}
    for name, spec in BACKBONES.items():
        observed_adapter_sha = sha256(spec["s1_adapter"] / "adapter_model.safetensors")
        if observed_adapter_sha != spec["s1_adapter_sha256"]:
            raise RuntimeError(
                f"frozen Stage-1 adapter changed for {name}: "
                f"expected {spec['s1_adapter_sha256']}, got {observed_adapter_sha}"
            )
        backbones[name] = {
            "task": file_record(spec["task"]),
            "eligibility": file_record(spec["eligibility"]),
            "candidate_bank": file_record(spec["bank"]),
            "candidate_bank_metadata": file_record(spec["bank_metadata"]),
            "stage1_adapter": str(spec["s1_adapter"].resolve()),
            "stage1_adapter_files": adapter_files(spec["s1_adapter"]),
            "expected_stage1_adapter_sha256": spec["s1_adapter_sha256"],
            "base_model": spec["base_model"],
            "base_model_assets": base_model_record(Path(spec["base_model"])),
        }
    code = {str(path.relative_to(ROOT)): file_record(path) for path in CODE_FILES}
    return {
        "schema": "pda-stage1-contract-v1",
        "dataset": "fb15k237_2",
        "stage": "stage1_validation_screen",
        "seed": 2026,
        "s1_adapter_reuse": True,
        "training_steps": STAGE1_STEPS,
        "checkpoint_every_steps": 4,
        "checkpoint_retention": 8,
        "resume_policy": "auto_resume_only_when_this_contract_sha256_matches",
        "runtime": runtime_record(),
        "candidate_source": "backbone_specific_frozen_full_train_only_bank",
        "candidate_sampler": {
            "listed_negative_k": 9,
            "listed_negative_source": "structure_counterfactual",
            "negative_sampling_mode": "structure_counterfactual",
            "counterfactual_uniform_mix": 1.0 / 3.0,
            "counterfactual_structure_weight": 1.0,
            "counterfactual_violation_weight": 1.0,
            "counterfactual_temperature": 0.25,
            "seed": 2026,
        },
        "validation_only": True,
        "test_data_loaded": False,
        "validation_cohort": {
            "source": str(VALID.resolve()),
            "source_rows": len(validation_source_record()["questions"]),
            "selection": "random.Random(20261209).sample_without_replacement_then_sort_indices",
            "selection_seed": VALIDATION_SEED,
            "count": VALIDATION_N,
            "source_indices_sha256": hashlib.sha256(",".join(map(str, indexes)).encode()).hexdigest(),
            "derived_file_sha256": hashlib.sha256(eval_bytes).hexdigest(),
        },
        "screen_thresholds": {
            "llama": {"trie_em_percent_min": 84.0, "direct_em_percent_min": 80.0},
            "qwen": {"trie_em_percent_min": 93.0, "direct_em_percent_min": 90.5, "rerank_h1_percent_min": 94.5},
        },
        "branch_objective": {
            "lambda_branch": BRANCH_WEIGHT,
            "temperature": BRANCH_TEMPERATURE,
            "full_context_token_targets": True,
            "reuse_generation_forward_logits": True,
            "causal_logit_shift": "logits[prompt_len+t-1] predicts input_ids[prompt_len+t]",
        },
        "sequence_objective": {
            "zero_lambda_candidate": 0.0,
            "joint_lambda_candidate": SEQUENCE_WEIGHT,
            "temperature": SEQUENCE_TEMPERATURE,
            "loss_type": "infonce",
        },
        "optimizer": {
            "per_device_train_batch_size": 1,
            "gradient_accumulation_steps": 512,
            "involve_qa_epochs": 5,
            "dtype": "bfloat16",
            "lora_r": 24,
            "lora_alpha": 48,
            "target_modules": ["down_proj", "up_proj", "gate_proj"],
            "adam_beta1": 0.9,
            "adam_beta2": 0.98,
            "adam_epsilon": 1e-8,
            "max_grad_norm": 1.0,
            "scheduler": "linear_over_full_5_epoch_horizon_with_32_step_rung",
            "model_specific_learning_rates": {name: spec["learning_rate"] for name, spec in BACKBONES.items()},
            "model_specific_weight_decays": {name: spec["weight_decay"] for name, spec in BACKBONES.items()},
        },
        "evaluation": {
            "modes": ["direct", "trie", "rerank"],
            "split": "validation",
            "count": VALIDATION_N,
            "max_new_tokens": 32,
            "generation_batch_size": 4,
            "candidate_batch_size": 2,
        },
        "source_files": source_records,
        "backbones": backbones,
        "code_files": code,
        "arms": [
            {"backbone": backbone, "method": method, "lambda_candidate": candidate_lambda,
             "lambda_branch": BRANCH_WEIGHT, "seed": 2026}
            for backbone, method, candidate_lambda in ARMS
        ],
    }


def contract_identity(contract: dict) -> tuple[str, bytes]:
    canonical = json.dumps(contract, sort_keys=True, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(canonical).hexdigest(), canonical


def acquire_contract(eval_bytes: bytes, indexes: list[int]) -> tuple[str, Path]:
    global _PILOT_LOCK_STREAM
    PILOT.mkdir(parents=True, exist_ok=True)
    lock_path = PILOT / ".pilot.lock"
    lock_stream = lock_path.open("a+")
    fcntl.flock(lock_stream.fileno(), fcntl.LOCK_EX)
    contract = build_contract(eval_bytes, indexes)
    expected_sha, _ = contract_identity(contract)
    contract_path = PILOT / "contract.json"
    hash_path = PILOT / "contract.sha256"
    if contract_path.exists() or hash_path.exists():
        if not contract_path.is_file() or not hash_path.is_file():
            raise RuntimeError("incomplete PDA contract lock; refusing to resume")
        saved = json.loads(contract_path.read_text(encoding="utf-8"))
        saved_sha, _ = contract_identity(saved)
        recorded_sha = hash_path.read_text(encoding="utf-8").strip()
        if saved_sha != recorded_sha:
            raise RuntimeError("saved contract bytes and contract.sha256 disagree")
        if saved_sha != expected_sha:
            archive_root = PILOT.parent / "archive"
            archive_root.mkdir(parents=True, exist_ok=True)
            destination = archive_root / f"pda_pilot_20261209_contract_mismatch_{saved_sha[:10]}_{datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')}"
            lock_stream.close()
            PILOT.rename(destination)
            PILOT.mkdir(parents=True, exist_ok=True)
            lock_stream = (PILOT / ".pilot.lock").open("a+")
            fcntl.flock(lock_stream.fileno(), fcntl.LOCK_EX)
            print(f"[contract] archived mismatched run at {destination}; restarting in a clean run directory", flush=True)
    elif any(path.name != ".pilot.lock" for path in PILOT.iterdir()):
        raise RuntimeError("PDA run directory has artifacts but no contract; archive it before continuing")
    if not contract_path.exists():
        cohort_path = PILOT / "inputs" / "processed_val_seed20261209_n10000.json"
        cohort_path.parent.mkdir(parents=True, exist_ok=True)
        cohort_path.write_bytes(eval_bytes)
        atomic_json(contract_path, contract)
        hash_path.write_text(expected_sha + "\n", encoding="ascii")
    else:
        cohort_path = PILOT / "inputs" / "processed_val_seed20261209_n10000.json"
        if not cohort_path.is_file() or sha256(cohort_path) != hashlib.sha256(eval_bytes).hexdigest():
            raise RuntimeError("validation cohort file differs from the frozen contract")
    _PILOT_LOCK_STREAM = lock_stream
    return expected_sha, cohort_path


def environment() -> dict[str, str]:
    env = os.environ.copy()
    include = [str(GRIP_EXP), str(HNG / "src"), str(HNG / "scripts"), str(ROOT)]
    inherited = env.get("PYTHONPATH", "")
    env["PYTHONPATH"] = os.pathsep.join(include + ([inherited] if inherited else []))
    env["PYTHONPYCACHEPREFIX"] = str(PILOT / ".pycache")
    env["TOKENIZERS_PARALLELISM"] = "false"
    env["GRIP_BASELINE_DIR"] = str(GRIP_EXP)
    return env


def emit_process(command: list[str], *, cwd: Path, env: dict[str, str], log_path: Path) -> float:
    log_path.parent.mkdir(parents=True, exist_ok=True)
    started = time.monotonic()
    with log_path.open("a", encoding="utf-8", buffering=1) as log:
        log.write(f"\n\n===== attempt started {utc_now()} =====\n")
        log.write("command=" + json.dumps(command, ensure_ascii=False) + "\n")
        process = subprocess.Popen(command, cwd=cwd, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1)
        assert process.stdout is not None
        for line in process.stdout:
            sys.stdout.write(line)
            sys.stdout.flush()
            log.write(line)
        return_code = process.wait()
        elapsed = time.monotonic() - started
        log.write(f"===== attempt ended {utc_now()} return_code={return_code} wall_seconds={elapsed:.3f} =====\n")
    if return_code != 0:
        raise subprocess.CalledProcessError(return_code, command)
    return elapsed


def arm_id(backbone: str, method: str) -> str:
    return f"{backbone}_{method.lower().replace('-', '_')}_seed2026"


def training_command(backbone: str, method: str, lambda_candidate: float, out: Path, eval_file: Path) -> list[str]:
    spec = BACKBONES[backbone]
    return [
        str(PYTHON), "-u", str(HNG / "scripts/train_listed_contrastive.py"),
        "--input_file", str(spec["task"]), "--eval_file", str(eval_file), "--output_dir", str(out),
        "--stage", "listed", "--s1_adapter", str(spec["s1_adapter"]), "--model_name", spec["model_name"],
        "--model_cache_dir", str(MODEL_CACHE), "--dtype", "bfloat16", "--lora_r", "24", "--lora_alpha", "48",
        "--target_modules", "down_proj", "up_proj", "gate_proj", "--num_train_epochs", "1",
        "--involve_qa_epochs", "5", "--per_device_train_batch_size", "1", "--gradient_accumulation_steps", "512",
        "--learning_rate", str(spec["learning_rate"]), "--weight_decay", str(spec["weight_decay"]),
        "--adam_epsilon", "1e-8", "--max_grad_norm", "1.0", "--lambda_candidate", str(lambda_candidate),
        "--temperature", str(SEQUENCE_TEMPERATURE), "--candidate_loss_type", "infonce",
        "--lambda_branch", str(BRANCH_WEIGHT), "--branch_temperature", str(BRANCH_TEMPERATURE),
        "--gen_max_length", "32", "--seed", "2026", "--listed_negative_k", "9",
        "--listed_negative_source", "structure_counterfactual", "--negative_sampling_mode", "structure_counterfactual",
        "--counterfactual_manifest", str(spec["bank"]), "--counterfactual_metadata", str(spec["bank_metadata"]),
        "--raw_dir", str(RAW), "--relation_text_file", str(RAW / "rel2text.json"),
        "--relation_eligibility", str(spec["eligibility"]), "--s1_gradient_checkpointing",
        "--stop_after_step", str(STAGE1_STEPS), "--save_steps", "4", "--save_total_limit", "8", "--defer_eval",
    ]


def evaluation_command(backbone: str, adapter: Path, eval_file: Path, mode: str, out: Path) -> list[str]:
    spec = BACKBONES[backbone]
    return [
        str(PYTHON), "-u", str(HNG / "scripts/evaluate_decoding_modes.py"),
        "--adapter-dir", str(adapter), "--model-name", spec["model_name"], "--model-cache-dir", str(MODEL_CACHE),
        "--eval-file", str(eval_file), "--output-dir", str(out), "--mode", mode,
        "--limit", "0", "--max-new-tokens", "32", "--generation-batch-size", "4",
        "--candidate-batch-size", "2", "--progress-every", "250", "--seed", "2026",
    ]


def run_train_arm(backbone: str, method: str, lambda_candidate: float, contract_sha: str, eval_file: Path) -> None:
    key = arm_id(backbone, method)
    out = PILOT / "arms" / key
    out.mkdir(parents=True, exist_ok=True)
    (out / "contract.sha256").write_text(contract_sha + "\n", encoding="ascii")
    command = training_command(backbone, method, lambda_candidate, out, eval_file)
    attempt = len(list((out / "logs").glob("train_attempt_*.log"))) + 1
    atomic_json(out / "commands" / f"train_attempt_{attempt:02d}.json", {"contract_sha256": contract_sha, "argv": command, "started_at_utc": utc_now()})
    elapsed = emit_process(command, cwd=HNG, env=environment(), log_path=out / "logs" / f"train_attempt_{attempt:02d}.log")
    adapter = out / "listed" / "adapter"
    if not (adapter / "adapter_model.safetensors").is_file():
        raise FileNotFoundError(f"training exited successfully but adapter is missing: {adapter}")
    atomic_json(out / "stage1_training_result.json", {
        "status": "trained", "contract_sha256": contract_sha, "backbone": backbone, "method": method,
        "seed": 2026, "lambda_candidate": lambda_candidate, "lambda_branch": BRANCH_WEIGHT,
        "adapter_dir": str(adapter), "adapter_sha256": file_record(adapter / "adapter_model.safetensors")["sha256"],
        "stage1_adapter": str(BACKBONES[backbone]["s1_adapter"]), "attempt": attempt,
        "attempt_wall_seconds": elapsed, "completed_at_utc": utc_now(),
    })


def run_eval_arm(backbone: str, method: str, contract_sha: str, eval_file: Path) -> dict:
    key = arm_id(backbone, method)
    arm = PILOT / "arms" / key
    if (arm / "contract.sha256").read_text(encoding="ascii").strip() != contract_sha:
        raise RuntimeError(f"arm contract mismatch: {key}")
    adapter = arm / "listed" / "adapter"
    summaries = {}
    for mode in ("direct", "trie", "rerank"):
        out = arm / "validation10000" / mode
        if not (out / "summary.json").is_file():
            command = evaluation_command(backbone, adapter, eval_file, mode, out)
            atomic_json(arm / "commands" / f"evaluate_{mode}.json", {"contract_sha256": contract_sha, "argv": command, "started_at_utc": utc_now()})
            emit_process(command, cwd=HNG, env=environment(), log_path=arm / "logs" / f"evaluate_{mode}.log")
        summary_path = out / "summary.json"
        if not summary_path.is_file():
            raise FileNotFoundError(f"evaluation summary missing: {summary_path}")
        summary = json.loads(summary_path.read_text(encoding="utf-8"))
        if summary.get("count") != VALIDATION_N:
            raise RuntimeError(f"{key}/{mode} evaluated {summary.get('count')} rows, expected {VALIDATION_N}")
        summaries[mode] = summary
    direct, trie, rerank = summaries["direct"], summaries["trie"], summaries["rerank"]
    row = {
        "backbone": backbone, "method": method, "seed": 2026,
        "count": VALIDATION_N,
        "direct_em_percent": direct["em_percent"], "direct_in_list_percent": direct["in_list_percent"],
        "trie_em_percent": trie["em_percent"], "trie_in_list_percent": trie["in_list_percent"],
        "rerank_h1_percent": rerank["rerank_h1_percent"], "rerank_mrr_percent": rerank["rerank_mrr_percent"],
        "rerank_h3_percent": rerank["rerank_h3_percent"], "rerank_in_list_percent": rerank["in_list_percent"],
        "gold_margin": rerank["mean_gold_vs_best_negative_margin"],
        "training_wall_seconds": json.loads((arm / "stage1_training_result.json").read_text())["attempt_wall_seconds"],
        "adapter_dir": str(adapter),
        "contract_sha256": contract_sha,
        "split": "validation",
    }
    atomic_json(arm / "validation10000" / "metrics.json", row)
    return row


def gate(row: dict) -> bool:
    if row["backbone"] == "llama":
        return row["trie_em_percent"] >= 84.0 and row["direct_em_percent"] >= 80.0
    return (
        row["trie_em_percent"] >= 93.0
        and row["direct_em_percent"] >= 90.5
        and row["rerank_h1_percent"] >= 94.5
    )


def write_stage1_report(rows: list[dict], contract_sha: str) -> list[str]:
    rows_by_arm = {(row["backbone"], row["method"]): row for row in rows}
    selected_methods = sorted({row["method"] for row in rows if gate(row)})
    selected_methods = selected_methods[:2]
    status = "go" if selected_methods else "no_go"
    payload = {
        "status": status,
        "contract_sha256": contract_sha,
        "split": "validation",
        "count": VALIDATION_N,
        "gate_passed_arms": [f"{row['backbone']} {row['method']}" for row in rows if gate(row)],
        "selected_methods": selected_methods,
        "metrics": rows,
        "created_at_utc": utc_now(),
    }
    atomic_json(PILOT / "stage1_comparison.json", payload)
    lines = [
        "# PDA Stage 1 validation screen",
        "",
        f"- Status: **{status.upper()}**",
        f"- Split/cohort: validation, {VALIDATION_N} rows; test was not loaded.",
        f"- Contract SHA-256: `{contract_sha}`",
        "",
        "| Backbone | Method | Direct EM | Trie EM | Rerank H@1 | MRR | H@3 | Gold margin | in_list (Trie) | Train wall (s) |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for row in rows:
        lines.append(
            f"| {row['backbone']} | {row['method']} | {row['direct_em_percent']:.2f}% | "
            f"{row['trie_em_percent']:.2f}% | {row['rerank_h1_percent']:.2f}% | "
            f"{row['rerank_mrr_percent']:.2f}% | {row['rerank_h3_percent']:.2f}% | "
            f"{row['gold_margin']:.5f} | {row['trie_in_list_percent']:.2f}% | {row['training_wall_seconds']:.1f} |"
        )
    lines.extend(["", "## Gate result", ""])
    if selected_methods:
        lines.append("Stage 1 passed. Selected PDA methods: " + ", ".join(selected_methods) + ".")
        lines.append("Stage 2 must preserve this contract and use only the locked method(s) on the test cohort after seed training is complete.")
    else:
        lines.append("No arm met its supplied threshold. Stage 2 is blocked by the predeclared Go/No-Go gate; see `stage1_error_analysis_20.json`.")
    (PILOT / "stage1_comparison.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    return selected_methods


def write_failure_analysis(rows: list[dict]) -> None:
    if not rows:
        return
    # Analyze the strongest new arm; all evidence remains on the validation cohort.
    best = max(rows, key=lambda row: (row["trie_em_percent"], row["direct_em_percent"]))
    key = arm_id(best["backbone"], best["method"])
    arm = PILOT / "arms" / key / "validation10000"
    modes = {}
    for mode in ("direct", "trie", "rerank"):
        path = arm / mode / "predictions.jsonl"
        modes[mode] = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
    if len({len(values) for values in modes.values()}) != 1:
        raise RuntimeError("validation error analysis requires aligned Direct/Trie/Rerank outputs")
    cases = []
    for i, (direct, trie, rerank) in enumerate(zip(modes["direct"], modes["trie"], modes["rerank"])):
        if not trie.get("correct") or not direct.get("correct"):
            cases.append((i, direct, trie, rerank))
    if not cases:
        cases = [(i, *[modes[m][i] for m in ("direct", "trie", "rerank")]) for i in range(min(20, len(modes["trie"])))]
    n = min(20, len(cases))
    selected = [cases[min(len(cases) - 1, int((j + 0.5) * len(cases) / n))] for j in range(n)]

    # Inspect full-context target tokenization using the same evaluation prompt builder.
    sys.path[:0] = [str(HNG / "src"), str(GRIP_EXP)]
    from transformers import AutoTokenizer
    from hard_negative_grip.decode_io import eval_samples
    from hard_negative_grip.task_file import load_graph_record
    from grip.tasks.eval_tasks.grip_eval import GRIPEvalDataset
    spec = BACKBONES[best["backbone"]]
    tokenizer = AutoTokenizer.from_pretrained(
        spec["base_model"], use_fast=True, local_files_only=True,
        padding=True, truncation=True, padding_side="left", truncation_side="left", max_length=4096,
    )
    if "[PAD]" not in tokenizer.get_vocab():
        if "<|finetune_right_pad_id|>" in tokenizer.get_vocab():
            tokenizer.pad_token = "<|finetune_right_pad_id|>"
        else:
            tokenizer.add_special_tokens({"pad_token": "[PAD]"})
    else:
        tokenizer.pad_token = "[PAD]"
    record = json.loads((PILOT / "inputs/processed_val_seed20261209_n10000.json").read_text(encoding="utf-8"))
    samples = eval_samples(record)
    dataset = GRIPEvalDataset(
        questions=[sample["question"] for sample in samples], answers=[sample["answer"] for sample in samples],
        tokenizer=tokenizer, graph=record["graph"], title=record.get("title", "fb15k237_2"), no_graph_context=True,
    )
    divergence_hist: dict[str, int] = {}
    examples = []
    for index, direct, trie, rerank in selected:
        prompt_tensor, question, _ = dataset[index]
        prompt_ids = prompt_tensor.reshape(-1).tolist()
        user_content = dataset.template.format(question=question, title=dataset.title) + dataset.answer_format
        prompt_text = dataset._format_chat_template(user_content)
        gold = str(trie["target"][0])
        prediction = str(trie["response"])
        eos = tokenizer.eos_token or ""
        def continuation(relation: str) -> list[int]:
            full = tokenizer.encode(prompt_text + f"<answer>{relation}</answer>{eos}", add_special_tokens=False)
            if full[:len(prompt_ids)] != prompt_ids:
                raise ValueError("failure audit prompt prefix is unstable")
            return full[len(prompt_ids):]
        gold_ids, prediction_ids = continuation(gold), continuation(prediction)
        difference = next((j for j, pair in enumerate(zip(gold_ids, prediction_ids)) if pair[0] != pair[1]), min(len(gold_ids), len(prediction_ids)))
        hist_key = str(difference)
        divergence_hist[hist_key] = divergence_hist.get(hist_key, 0) + 1
        examples.append({
            "question_id": trie["question_id"], "question": trie["question"], "gold": gold,
            "direct_response": direct["response"], "direct_correct": direct["correct"],
            "trie_response": prediction, "trie_correct": trie["correct"],
            "rerank_response": rerank["response"], "rerank_correct": rerank["correct"],
            "rerank_rank": rerank["rank"], "gold_margin": rerank["gold_margin"],
            "first_gold_trie_divergence_t": difference,
            "interpretation": "first difference between full-context <answer>+relation+closing+EOS target slices; logits predicting t use prompt_len+t-1",
        })
    train_meta = json.loads((PILOT / "arms" / key / "listed" / "adapter" / "run_metadata.json").read_text(encoding="utf-8"))
    atomic_json(PILOT / "stage1_error_analysis_20.json", {
        "status": "completed", "split": "validation", "cohort_count": VALIDATION_N,
        "best_trie_arm": {"backbone": best["backbone"], "method": best["method"]},
        "selected_error_count": len(examples), "selection": "20 evenly spaced rows among Direct-wrong or Trie-wrong rows in validation order",
        "first_divergence_t_histogram": divergence_hist,
        "last_microbatch_generation_loss": train_meta.get("last_microbatch_generation_loss"),
        "last_microbatch_branch_loss": train_meta.get("last_microbatch_branch_loss"),
        "examples": examples,
    })


def run_all(contract_sha: str, eval_file: Path) -> None:
    rows = []
    for backbone, method, lambda_candidate in ARMS:
        key = arm_id(backbone, method)
        arm = PILOT / "arms" / key
        print(f"\n=== PDA screen: {backbone} {method} ===", flush=True)
        if not (arm / "stage1_training_result.json").is_file():
            run_train_arm(backbone, method, lambda_candidate, contract_sha, eval_file)
        else:
            if (arm / "contract.sha256").read_text(encoding="ascii").strip() != contract_sha:
                raise RuntimeError(f"completed arm has a different contract: {key}")
        rows.append(run_eval_arm(backbone, method, contract_sha, eval_file))
    selected = write_stage1_report(rows, contract_sha)
    if selected:
        atomic_json(PILOT / "stage1_gate.json", {
            "status": "go", "selected_methods": selected,
            "passing_arms": [f"{r['backbone']} {r['method']}" for r in rows if gate(r)],
            "next_stage": "stage2_three_seed", "contract_sha256": contract_sha,
            "created_at_utc": utc_now(),
        })
        print(f"[gate] GO; selected methods={selected}", flush=True)
    else:
        write_failure_analysis(rows)
        atomic_json(PILOT / "stage1_gate.json", {
            "status": "no_go", "selected_methods": [], "next_stage": "stop_and_review_20_validation_errors",
            "contract_sha256": contract_sha, "created_at_utc": utc_now(),
        })
        print("[gate] NO-GO; wrote 20 validation error cases; no three-seed run was started", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--phase", choices=("prepare", "run", "train", "evaluate", "gate"), default="run")
    args = parser.parse_args()
    if not PYTHON.is_file():
        raise FileNotFoundError(PYTHON)
    cuda_check = subprocess.run(
        [str(PYTHON), "-c", "import torch; print(torch.cuda.is_available())"],
        capture_output=True,
        text=True,
        check=True,
    ).stdout.strip()
    if cuda_check != "True":
        raise RuntimeError(f"guardenv reports CUDA unavailable: {cuda_check!r}")
    eval_bytes, indexes, _cohort = validation_cohort_bytes()
    contract_sha, eval_file = acquire_contract(eval_bytes, indexes)
    atomic_json(PILOT / "runtime.json", {
        "python": str(PYTHON), "started_at_utc": utc_now(), "contract_sha256": contract_sha,
        "cuda_available": cuda_check,
        "versions": runtime_record(),
        "pythonpath": environment()["PYTHONPATH"],
    })
    if args.phase == "prepare":
        print(f"[contract] frozen contract_sha256={contract_sha}; no training started", flush=True)
        return
    if args.phase in {"run", "train"}:
        for backbone, method, lambda_candidate in ARMS:
            run_train_arm(backbone, method, lambda_candidate, contract_sha, eval_file)
            if args.phase == "run":
                run_eval_arm(backbone, method, contract_sha, eval_file)
    if args.phase in {"run", "evaluate"}:
        if args.phase == "evaluate":
            for backbone, method, _ in ARMS:
                run_eval_arm(backbone, method, contract_sha, eval_file)
    if args.phase == "gate":
        rows = [json.loads((PILOT / "arms" / arm_id(backbone, method) / "validation10000" / "metrics.json").read_text())
                for backbone, method, _ in ARMS]
        selected = write_stage1_report(rows, contract_sha)
        if selected:
            atomic_json(PILOT / "stage1_gate.json", {"status": "go", "selected_methods": selected,
                "passing_arms": [f"{r['backbone']} {r['method']}" for r in rows if gate(r)],
                "next_stage": "stage2_three_seed", "contract_sha256": contract_sha, "created_at_utc": utc_now()})
        else:
            write_failure_analysis(rows)
            atomic_json(PILOT / "stage1_gate.json", {"status": "no_go", "selected_methods": [],
                "next_stage": "stop_and_review_20_validation_errors", "contract_sha256": contract_sha, "created_at_utc": utc_now()})
    if args.phase == "run":
        rows = [json.loads((PILOT / "arms" / arm_id(backbone, method) / "validation10000" / "metrics.json").read_text())
                for backbone, method, _ in ARMS]
        selected = write_stage1_report(rows, contract_sha)
        if selected:
            atomic_json(PILOT / "stage1_gate.json", {"status": "go", "selected_methods": selected,
                "passing_arms": [f"{r['backbone']} {r['method']}" for r in rows if gate(r)],
                "next_stage": "stage2_three_seed", "contract_sha256": contract_sha, "created_at_utc": utc_now()})
            print(f"[gate] GO; selected methods={selected}; stage 2 is eligible", flush=True)
        else:
            write_failure_analysis(rows)
            atomic_json(PILOT / "stage1_gate.json", {"status": "no_go", "selected_methods": [],
                "next_stage": "stop_and_review_20_validation_errors", "contract_sha256": contract_sha, "created_at_utc": utc_now()})
            print("[gate] NO-GO; wrote 20 validation error cases; do not start three-seed training", flush=True)
    print(f"[contract] {contract_sha}", flush=True)


if __name__ == "__main__":
    main()
