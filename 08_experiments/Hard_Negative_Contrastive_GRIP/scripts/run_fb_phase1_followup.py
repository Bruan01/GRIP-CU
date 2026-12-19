#!/usr/bin/env python3
"""Run one registered FB15K237-2 fixed-32 preference experiment."""
from __future__ import annotations

import argparse
import hashlib
import importlib.metadata
import json
import os
import shutil
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

HNG = Path(__file__).resolve().parents[1]
ROOT = HNG.parents[1]
BASELINE = ROOT / "13_base_method/grip-exp"
PYTHON = Path("/home/kieran/miniconda3/envs/guardenv/bin/python")
MODEL_CACHE = Path("/mnt/e/GRIP-CU/model_cache")
SOURCE_RUN = Path("/home/kieran/grip-cu-runs/fb_random9_control_20261105_seed2026")
FOLLOWUP_ROOT = Path("/home/kieran/grip-cu-runs/fb_phase1_followups_20261203")
SCRIPT_REL = Path("08_experiments/Hard_Negative_Contrastive_GRIP")
sys.path[:0] = [str(HNG / "src"), str(HNG / "scripts"), str(BASELINE)]

from hard_negative_grip.matched_control import read_json, sha256, training_command, write_json

LAMBDA = 0.11229873660012951
TAU_C = 0.8863961214238169
GAMMA = 0.5
SAMPLER = {"uniform_mix": 1.0 / 3.0, "structure_weight": 1.0, "violation_weight": 1.0, "temperature": 0.25}
# Save more often so a WSL/host restart loses at most a few optimizer steps.
CHECKPOINT_SAVE_STEPS = 4


def now() -> str:
    return datetime.now(timezone.utc).isoformat()


def hash_files(paths: list[Path]) -> dict[str, str]:
    return {str(path): sha256(path) for path in paths}


def json_spec(spec: dict) -> dict:
    return {key: str(value) if isinstance(value, Path) else value for key, value in spec.items()}


def atomic_json(path: Path, payload: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_name(path.name + ".tmp")
    temp.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    temp.replace(path)


def set_flag(command: list[str], flag: str, value: str) -> None:
    try:
        index = command.index(flag)
    except ValueError:
        command.extend([flag, value])
    else:
        command[index + 1] = value


def remove_flag(command: list[str], flag: str) -> None:
    while flag in command:
        index = command.index(flag)
        del command[index:index + 2]


def snapshot_code(run: Path) -> tuple[Path, dict]:
    snapshot_root = run / "code_snapshot"
    snapshot_hng = snapshot_root / SCRIPT_REL
    if not snapshot_hng.exists():
        snapshot_hng.parent.mkdir(parents=True, exist_ok=True)
        shutil.copytree(HNG, snapshot_hng, ignore=shutil.ignore_patterns("__pycache__", "*.pyc", "results"))
    baseline_link = snapshot_root / "13_base_method/grip-exp"
    baseline_link.parent.mkdir(parents=True, exist_ok=True)
    if not baseline_link.exists() and not baseline_link.is_symlink():
        baseline_link.symlink_to(BASELINE.resolve(), target_is_directory=True)
    files = sorted(p for p in snapshot_hng.rglob("*.py") if "__pycache__" not in p.parts)
    digest = hashlib.sha256()
    manifest = []
    for path in files:
        relative = str(path.relative_to(snapshot_root))
        file_hash = sha256(path)
        digest.update(relative.encode("utf-8"))
        digest.update(file_hash.encode("ascii"))
        manifest.append({"path": relative, "sha256": file_hash, "bytes": path.stat().st_size})
    baseline_files = sorted(
        path for path in BASELINE.rglob("*.py")
        if "__pycache__" not in path.parts and ".venv" not in path.parts
    )
    baseline_digest = hashlib.sha256()
    baseline_manifest = []
    for path in baseline_files:
        relative = str(path.relative_to(BASELINE))
        file_hash = sha256(path)
        baseline_digest.update(relative.encode("utf-8"))
        baseline_digest.update(file_hash.encode("ascii"))
        baseline_manifest.append({"path": relative, "sha256": file_hash, "bytes": path.stat().st_size})
    record = {
        "code_digest": digest.hexdigest(), "files": manifest,
        "baseline_path": str(baseline_link), "baseline_code_digest": baseline_digest.hexdigest(),
        "baseline_python_files": baseline_manifest,
    }
    atomic_json(run / "code_snapshot_manifest.json", record)
    return snapshot_hng, record


def experiment_spec(name: str, seed: int) -> dict:
    if name == "tf_cl":
        bank_dir = FOLLOWUP_ROOT / f"tf_cl_seed{seed}"
        return {
            "name": f"tf_cl_seed{seed}", "source": "tf_cl", "seed": seed,
            "bank": bank_dir / "tf_cl_k9.jsonl", "metadata": bank_dir / "metadata.json",
            "loss": "infonce", "negative_sampling_mode": "random",
        }
    if name in {"simpo_listwise", "hard_pairwise_simpo"}:
        return {
            "name": f"{name}_seed{seed}", "source": "structure_counterfactual", "seed": seed,
            "bank": SOURCE_RUN / "reference/counterfactual_bank.jsonl",
            "metadata": SOURCE_RUN / "reference/metadata.json",
            "loss": name, "negative_sampling_mode": "structure_counterfactual",
        }
    if name == "coarse_m30":
        bank_dir = FOLLOWUP_ROOT / "coarse_m30_seed2026"
        return {
            "name": "coarse_m30_seed2026", "source": "structure_counterfactual", "seed": seed,
            "bank": bank_dir / "coarse_m30_k9.jsonl", "metadata": bank_dir / "metadata.json",
            "loss": "infonce", "negative_sampling_mode": "structure_counterfactual",
        }
    raise ValueError(f"unknown experiment: {name}")


def build_command(spec: dict, run: Path, snapshot_hng: Path) -> list[str]:
    reference = read_json(SOURCE_RUN / "reference/run_config.json")
    command = training_command(
        str(PYTHON), snapshot_hng / "scripts/train_listed_contrastive.py", reference,
        inputs=SOURCE_RUN / "inputs", bank=spec["bank"], output=run / "training",
        model_cache=MODEL_CACHE,
    )
    set_flag(command, "--listed_negative_source", spec["source"])
    set_flag(command, "--negative_sampling_mode", spec["negative_sampling_mode"])
    set_flag(command, "--listed_negative_seed", str(spec["seed"]))
    set_flag(command, "--seed", str(spec["seed"]))
    set_flag(command, "--candidate_loss_type", spec["loss"])
    set_flag(command, "--temperature", str(TAU_C))
    set_flag(command, "--preference_gamma", str(GAMMA))
    set_flag(command, "--lambda_candidate", str(LAMBDA))
    set_flag(command, "--save_steps", str(CHECKPOINT_SAVE_STEPS))
    if spec["source"] == "structure_counterfactual":
        remove_flag(command, "--random_manifest")
        set_flag(command, "--counterfactual_manifest", str(spec["bank"]))
        set_flag(command, "--counterfactual_metadata", str(spec["metadata"]))
        for key, value in SAMPLER.items():
            set_flag(command, "--counterfactual_" + key, str(value))
    return command


def run_logged(command: list[str], *, log_path: Path, env: dict[str, str], cwd: Path) -> None:
    log_path.parent.mkdir(parents=True, exist_ok=True)
    with log_path.open("a", encoding="utf-8") as log:
        log.write(f"\n[{now()}] COMMAND {json.dumps(command, ensure_ascii=False)}\n")
        log.flush()
        result = subprocess.run(command, cwd=cwd, env=env, stdout=log, stderr=subprocess.STDOUT)
        log.write(f"\n[{now()}] EXIT_CODE {result.returncode}\n")
        log.flush()
    if result.returncode:
        raise subprocess.CalledProcessError(result.returncode, command)


def run_evaluation(spec: dict, run: Path, *, mode: str, snapshot_hng: Path, env: dict[str, str]) -> dict:
    command = [
        str(PYTHON), str(snapshot_hng / "scripts/evaluate_decoding_modes.py"),
        "--adapter-dir", str(run / "training/listed/adapter"),
        "--model-name", "qwen-7b", "--model-cache-dir", str(MODEL_CACHE),
        "--eval-file", str(SOURCE_RUN / "inputs/test.json"),
        "--output-dir", str(run / "evaluation" / mode), "--mode", mode,
        "--max-new-tokens", "32", "--generation-batch-size", "2",
        "--candidate-batch-size", "2",
    ]
    run_logged(command, log_path=run / "evaluation" / f"{mode}.log", env=env, cwd=ROOT)
    return read_json(run / "evaluation" / mode / "summary.json")


def cleanup_verified_checkpoints(run: Path) -> dict:
    trainer_dir = run / "training/trainer_listed"
    checkpoints = sorted(trainer_dir.glob("checkpoint-*"), key=lambda p: int(p.name.split("-")[-1]))
    if not checkpoints:
        return {"status": "already_clean", "removed_bytes": 0, "removed_checkpoints": []}
    final_state = checkpoints[-1] / "trainer_state.json"
    if not final_state.is_file():
        raise ValueError("cannot clean checkpoints without retaining the final trainer state")
    retained_state = run / "training/trainer_state_step32.json"
    shutil.copy2(final_state, retained_state)
    retained = read_json(retained_state)
    if int(retained.get("global_step", -1)) != 32:
        raise ValueError("refusing cleanup: last retained checkpoint is not step 32")
    removed = []
    for checkpoint in checkpoints:
        total = sum(p.stat().st_size for p in checkpoint.rglob("*") if p.is_file())
        shutil.rmtree(checkpoint)
        removed.append({"path": str(checkpoint), "bytes": total})
    summary = {"status": "removed_after_verified_evaluation", "removed_checkpoints": removed,
               "removed_bytes": sum(item["bytes"] for item in removed),
               "retained_trainer_state": str(retained_state), "global_step": 32}
    atomic_json(run / "checkpoint_cleanup.json", summary)
    return summary


def execute(name: str, seed: int, *, evaluate_rerank: bool = False) -> dict:
    spec = experiment_spec(name, seed)
    run = FOLLOWUP_ROOT / spec["name"]
    run.mkdir(parents=True, exist_ok=True)
    if not spec["bank"].is_file() or not spec["metadata"].is_file():
        raise FileNotFoundError(f"candidate bank/metadata missing for {spec['name']}")
    if shutil.disk_usage(run).free < 40 * 1024**3:
        raise RuntimeError("less than 40 GiB free on Linux run volume; refusing to start GPU training")
    # This campaign writes run outputs, temporary files, and Python caches under
    # /home; C: only hosts the source checkout. Keep the model-cache volume
    # reserve because the base weights are read there.
    if shutil.disk_usage(MODEL_CACHE).free < 4 * 1024**3:
        raise RuntimeError("model-cache volume reserve too low; refusing to start GPU training")

    snapshot_hng, code_record = snapshot_code(run)
    command = build_command(spec, run, snapshot_hng)
    source_files = [
        SOURCE_RUN / "inputs/task.json", SOURCE_RUN / "inputs/validation.json",
        SOURCE_RUN / "inputs/test.json", SOURCE_RUN / "inputs/raw/train.txt",
        SOURCE_RUN / "inputs/raw/rel2text.json", SOURCE_RUN / "inputs/relation_eligibility.json",
        SOURCE_RUN / "inputs/stage1_adapter/adapter_config.json",
        SOURCE_RUN / "inputs/stage1_adapter/adapter_model.safetensors",
        spec["bank"], spec["metadata"], MODEL_CACHE / "Qwen--Qwen2.5-7B-Instruct/config.json",
        MODEL_CACHE / "Qwen--Qwen2.5-7B-Instruct/model.safetensors.index.json",
    ]
    contract = {
        "schema": "fb15k237-2-phase1-followup-v1", "created_at_utc": now(),
        "experiment": json_spec(spec), "optimizer_steps": 32, "scheduler_horizon": 120,
        "checkpoint_save_steps": CHECKPOINT_SAVE_STEPS,
        "test_evaluation_after_training_only": True, "code_digest": code_record["code_digest"],
        "baseline_code_digest": code_record["baseline_code_digest"],
        "input_hashes": hash_files(source_files), "training_argv": command,
        "train_known_filter_splits": ["train"], "model_cache": str(MODEL_CACHE),
        "gpu": "RTX 3090", "dtype": "bfloat16", "storage_root": str(run),
        "software_environment": {
            "python": sys.version.split()[0],
            "torch": importlib.metadata.version("torch"),
            "transformers": importlib.metadata.version("transformers"),
            "peft": importlib.metadata.version("peft"),
        },
    }
    contract_path = run / "contract.json"
    if contract_path.exists() and read_json(contract_path) != contract:
        # A retry may have a new timestamp; compare fixed identity fields instead.
        previous = read_json(contract_path)
        if (previous.get("experiment") != contract["experiment"]
                or previous.get("input_hashes") != contract["input_hashes"]
                or previous.get("code_digest") != contract["code_digest"]
                or previous.get("baseline_code_digest") != contract["baseline_code_digest"]
                or previous.get("training_argv") != contract["training_argv"]):
            raise ValueError("existing run contract differs; refusing to overwrite run identity")
    else:
        atomic_json(contract_path, contract)
    atomic_json(run / "command.json", {"argv": command, "cwd": str(ROOT), "python": str(PYTHON)})
    env = dict(os.environ)
    env.update({
        "PYTHONPYCACHEPREFIX": str(FOLLOWUP_ROOT / ".pycache"),
        "HF_HOME": str(FOLLOWUP_ROOT / ".cache/huggingface"),
        "HUGGINGFACE_HUB_CACHE": str(FOLLOWUP_ROOT / ".cache/huggingface/hub"),
        "TRANSFORMERS_CACHE": str(FOLLOWUP_ROOT / ".cache/huggingface/hub"),
        "TORCH_HOME": str(FOLLOWUP_ROOT / ".cache/torch"),
        "TMPDIR": str(FOLLOWUP_ROOT / ".tmp"),
        "TOKENIZERS_PARALLELISM": "false",
        "CUDA_VISIBLE_DEVICES": "0",
        "GRIP_BASELINE_DIR": str(run / "code_snapshot/13_base_method/grip-exp"),
    })
    snapshot_root = snapshot_hng.parents[1]
    env["PYTHONPATH"] = os.pathsep.join([
        str(snapshot_root), env["GRIP_BASELINE_DIR"], str(snapshot_hng / "src"),
        str(snapshot_hng / "scripts"), env.get("PYTHONPATH", ""),
    ])
    Path(env["TMPDIR"]).mkdir(parents=True, exist_ok=True)
    status_path = run / "status.json"
    status = {"status": "running", "stage": "training", "started_at_utc": now(), "experiment": json_spec(spec)}
    atomic_json(status_path, status)
    try:
        metadata_path = run / "training/listed/adapter/run_metadata.json"
        if not metadata_path.is_file():
            run_logged(command, log_path=run / "training/train.log", env=env, cwd=ROOT)
        train_metadata = read_json(metadata_path)
        if (int(train_metadata.get("trainer_global_step", -1)) != 32
                or int(train_metadata.get("trainer_max_steps", -1)) != 120
                or train_metadata.get("candidate_loss_type", "infonce") != spec["loss"]):
            raise ValueError("trained adapter failed the registered 32/120/loss contract")
        direct = run_evaluation(spec, run, mode="direct", snapshot_hng=snapshot_hng, env=env)
        if direct.get("count") != 10000:
            raise ValueError("direct test evaluation is incomplete")
        rerank = None
        if evaluate_rerank:
            rerank = run_evaluation(spec, run, mode="rerank", snapshot_hng=snapshot_hng, env=env)
            if rerank.get("count") != 10000:
                raise ValueError("10-option rerank evaluation is incomplete")
        cleanup = cleanup_verified_checkpoints(run)
        result = {
            "status": "completed", "experiment": json_spec(spec), "training": train_metadata,
            "direct": direct, "rerank": rerank, "checkpoint_cleanup": cleanup,
            "completed_at_utc": now(),
        }
        atomic_json(run / "result.json", result)
        atomic_json(status_path, {"status": "completed", "stage": "report", "result": result})
        return result
    except BaseException as exc:
        atomic_json(status_path, {
            "status": "failed", "stage": status.get("stage"), "error": repr(exc),
            "failed_at_utc": now(), "experiment": json_spec(spec),
        })
        raise


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("case", choices=("tf_cl", "simpo_listwise", "hard_pairwise_simpo", "coarse_m30"))
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument("--evaluate-rerank", action="store_true",
                        help="also run the 10-option reranker on all 10,000 test questions")
    args = parser.parse_args()
    if Path(sys.executable).resolve() != PYTHON.resolve():
        raise SystemExit(f"Use the registered Python: {PYTHON}")
    result = execute(args.case, args.seed, evaluate_rerank=args.evaluate_rerank)
    print(json.dumps({
        "experiment": result["experiment"]["name"],
        "direct_em_percent": result["direct"]["em_percent"],
        "in_list_percent": result["direct"]["in_list_percent"],
        "rerank_h1_percent": result["rerank"]["rerank_h1_percent"] if result["rerank"] else None,
        "rerank_margin": result["rerank"]["mean_gold_vs_best_negative_margin"] if result["rerank"] else None,
    }, ensure_ascii=False, indent=2), flush=True)


if __name__ == "__main__":
    main()
