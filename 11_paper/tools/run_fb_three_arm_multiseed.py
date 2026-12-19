#!/usr/bin/env python3
"""Run a storage-conscious three-arm FB15K237-2 seed expansion.

The controller reuses the audited seed-2026 frozen code, Stage-1 adapter,
task/evaluation inputs, and train-only B1 score cache. It creates seed-specific
Full and Random-9 banks, then trains and directly evaluates one arm at a time.
"""
from __future__ import annotations

import argparse
import csv
import gzip
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time
from datetime import datetime, timezone

ROOT = Path(__file__).resolve().parents[2]
PYTHON = Path("/home/kieran/miniconda3/envs/guardenv/bin/python")
SOURCE_RUN = Path("/home/kieran/grip-cu-runs/fb_random9_control_20261105_seed2026")
ROOT_RUN = Path("/home/kieran/grip-cu-runs/fb_three_arm_multiseed_20261201")
MODEL_CACHE = Path("/mnt/e/GRIP-CU/model_cache")
FB_ASSETS = ROOT / "08_experiments/Hard_Negative_Contrastive_GRIP/results/hpo/stage2_three_dataset_20261030/fb15k237_2/assets"
SCORES = FB_ASSETS / "b1_train_scores/candidate_scores.jsonl"
SCORE_META = FB_ASSETS / "b1_train_scores/metadata.json"
FULL_2026 = FB_ASSETS / "k9/counterfactual_bank.jsonl"
ARTIFACTS = ROOT / "11_paper/artifacts/fb_three_arm_multiseed_20261201"
SEEDS = (2027, 2028)
ARMS = ("full", "random9", "generation_only")
FULL_SAMPLER = {"uniform_mix": 1.0 / 3.0, "structure_weight": 1.0,
                "violation_weight": 1.0, "temperature": 0.25}

sys.path.insert(0, str(SOURCE_RUN / "code_snapshot/08_experiments/Hard_Negative_Contrastive_GRIP/src"))
sys.path.insert(0, str(SOURCE_RUN / "code_snapshot/13_base_method/grip-exp"))
sys.path.insert(0, str(SOURCE_RUN / "code_snapshot/08_experiments/Hard_Negative_Contrastive_GRIP/scripts"))
from hard_negative_grip.frozen_random import score_groups, uniform_bank_row, validate_frozen_random_manifest
from hard_negative_grip.matched_control import (
    audit_predictions, parameter_diff, read_json, sha256, training_command, write_csv, write_json,
)
from hard_negative_grip.official_lists import load_train_relation_order
from hard_negative_grip.decode_io import eval_samples
from hard_negative_grip.task_file import (
    known_pair_relations, load_graph_record, load_counterfactual_manifest,
    validate_structure_counterfactual_manifest,
)

HNG_REL = Path("08_experiments/Hard_Negative_Contrastive_GRIP")
BASE_REL = Path("13_base_method/grip-exp")


def now() -> str:
    return datetime.now(timezone.utc).isoformat()


def require(ok: bool, message: str) -> None:
    if not ok:
        raise RuntimeError(message)


def dump_json(path: Path, value) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    tmp.replace(path)


def jsonl(path: Path) -> list[dict]:
    with path.open(encoding="utf-8") as stream:
        return [json.loads(line) for line in stream if line.strip()]


def append_event(path: Path, event: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as stream:
        stream.write(json.dumps({"at": now(), **event}, ensure_ascii=False) + "\n")


def capture(argv: list[str]) -> dict:
    try:
        result = subprocess.run(argv, capture_output=True, text=True, timeout=30)
        return {"returncode": result.returncode, "stdout": result.stdout.strip(),
                "stderr": result.stderr.strip()}
    except (OSError, subprocess.TimeoutExpired) as exc:
        return {"error": repr(exc)}


def runtime_env(run: Path) -> dict[str, str]:
    code = SOURCE_RUN / "code_snapshot"
    env = os.environ.copy()
    env.update({
        "PYTHONPATH": os.pathsep.join([
            str(code / BASE_REL), str(code / HNG_REL / "src"), str(code / HNG_REL / "scripts")]),
        "GRIP_BASELINE_DIR": str(code / BASE_REL),
        "GRIP_REUSE_CACHE": str(run / "reuse_cache"),
        "PYTHONUNBUFFERED": "1", "HF_HUB_OFFLINE": "1", "TRANSFORMERS_OFFLINE": "1",
        "TOKENIZERS_PARALLELISM": "false", "PYTHONDONTWRITEBYTECODE": "1",
    })
    return env


def verify_source() -> dict:
    require(PYTHON.is_file(), f"project Python missing: {PYTHON}")
    require((SOURCE_RUN / "contract.json").is_file(), "audited seed-2026 source run missing")
    source_contract = read_json(SOURCE_RUN / "contract.json")
    for relative, record in source_contract["immutable_artifacts"].items():
        path = SOURCE_RUN / relative
        require(path.is_file() and sha256(path) == record["sha256"],
                f"seed-2026 frozen input/code changed: {relative}")
    full_wiring = read_json(SOURCE_RUN / "reference/wiring.json")
    random_wiring = read_json(SOURCE_RUN / "bank/wiring.json")
    require(random_wiring["source_scores_sha256"] == sha256(SCORES), "B1 train score cache hash changed")
    require(read_json(SCORE_META)["filter_splits"] == ["train"], "B1 cache is not train-filtered")
    require(read_json(SCORE_META)["number_of_qa"] == 3109, "unexpected B1 score coverage")
    require(sha256(SOURCE_RUN / "reference/counterfactual_bank.jsonl") ==
            full_wiring["manifest_sha256"],
            "seed-2026 Full bank is inconsistent with its wiring")
    require(sha256(FULL_2026) == full_wiring["manifest_sha256"],
            "Full bank source is not the audited seed-2026 bank")
    require(MODEL_CACHE.is_dir() and (MODEL_CACHE / "Qwen--Qwen2.5-7B-Instruct").is_dir(),
            "offline Qwen2.5-7B model cache is missing")
    require((MODEL_CACHE / "Qwen--Qwen2.5-7B-Instruct/model.safetensors.index.json").is_file(),
            "offline Qwen model shard index is missing")
    test = SOURCE_RUN / "inputs/test.json"
    test_data = load_graph_record(test)
    require(len(eval_samples(test_data)) == 10000, "test input is not the audited 10,000-question cohort")
    return {
        "source_run": str(SOURCE_RUN), "source_contract_sha256": sha256(SOURCE_RUN / "contract.json"),
        "shared_code_snapshot": str(SOURCE_RUN / "code_snapshot"),
        "shared_inputs": str(SOURCE_RUN / "inputs"),
        "stage1_adapter_sha256": sha256(SOURCE_RUN / "inputs/stage1_adapter/adapter_model.safetensors"),
        "task_sha256": sha256(SOURCE_RUN / "inputs/task.json"),
        "test_sha256": sha256(test), "validation_sha256": sha256(SOURCE_RUN / "inputs/validation.json"),
        "B1_scores": str(SCORES), "B1_scores_sha256": sha256(SCORES),
        "B1_scores_bytes": SCORES.stat().st_size,
        "seed2026_full_bank_sha256": sha256(FULL_2026),
        "model_cache": str(MODEL_CACHE),
        "project_python": str(PYTHON),
    }


def make_random_bank(scores: Path, raw: Path, inputs: Path, output: Path, seed: int) -> dict:
    if output.exists():
        existing_bank = output / "random9.jsonl"
        existing_wiring = output / "wiring.json"
        if existing_bank.is_file() and existing_wiring.is_file():
            wiring = read_json(existing_wiring)
            if (wiring.get("seed") == seed and wiring.get("source_scores_sha256") == sha256(scores)
                    and wiring.get("candidate_file_sha256") == sha256(existing_bank)
                    and len(jsonl(existing_bank)) == 3109):
                return wiring
        shutil.rmtree(output)
    output.mkdir(parents=True, exist_ok=True)
    vocabulary = load_train_relation_order(raw, relation_text_file=raw / "rel2text.json")
    known = known_pair_relations(raw, splits=("train",), relation_text_file=raw / "rel2text.json",
                                 entity_text_file=inputs / "entity2text_train.txt")
    bank_path = output / "random9.jsonl"
    audit_path = output / "pool_audit.jsonl"
    seen: set[str] = set()
    pool_sizes = []
    count = 0
    with bank_path.open("w", encoding="utf-8") as bank_out, audit_path.open("w", encoding="utf-8") as audit_out:
        for group in score_groups(scores):
            qid = str(group[0]["qa_id"])
            require(qid not in seen, f"duplicate score group {qid}")
            pair = {(row["head_entity"], row["tail_entity"]) for row in group}
            require(len(pair) == 1, f"score group has multiple entity pairs: {qid}")
            entity_pair = next(iter(pair))
            require(entity_pair in known, f"unverified train entity pair for {qid}")
            row, audit = uniform_bank_row(group, relation_order=vocabulary,
                                          known_relations=known[entity_pair], seed=seed, k=9)
            bank_out.write(json.dumps(row, ensure_ascii=False) + "\n")
            audit_out.write(json.dumps(audit, ensure_ascii=False) + "\n")
            seen.add(qid)
            pool_sizes.append(audit["pool_size"])
            count += 1
    manifest = {row["question_id"]: row for row in jsonl(bank_path)}
    validate_frozen_random_manifest(manifest, k=9)
    require(count == 3109, f"random bank has {count} rows, expected 3109")
    wiring = {
        "n_qa_scored": count, "k": 9, "seed": seed, "vocabulary_size": len(vocabulary),
        "min_pool": min(pool_sizes), "max_pool": max(pool_sizes), "train_only": True,
        "filter_splits": ["train"], "source_scores": str(scores.resolve()),
        "source_scores_sha256": sha256(scores), "candidate_file_sha256": sha256(bank_path),
    }
    dump_json(output / "wiring.json", wiring)
    return wiring


def build_full_bank(seed: int, out: Path) -> dict:
    if out.exists():
        bank_path = out / "counterfactual_bank.jsonl"
        metadata_path = out / "metadata.json"
        wiring_path = out / "wiring.json"
        if bank_path.is_file() and metadata_path.is_file() and wiring_path.is_file():
            metadata = read_json(metadata_path)
            if (metadata.get("parameters") == {**FULL_SAMPLER, "seed": seed}
                    and metadata.get("rows_written") == 3109 and metadata.get("rows_failed") == 0
                    and read_json(wiring_path).get("manifest_sha256") == sha256(bank_path)):
                validate_structure_counterfactual_manifest(load_counterfactual_manifest(bank_path), k=9)
                return {"bank_sha256": sha256(bank_path), "metadata_sha256": sha256(metadata_path),
                        "rows": metadata.get("rows_written"), "parameters": metadata.get("parameters")}
        shutil.rmtree(out)
    out.mkdir(parents=True, exist_ok=True)
    script = SOURCE_RUN / "code_snapshot" / HNG_REL / "scripts/build_structure_counterfactual_bank.py"
    argv = [str(PYTHON), str(script), "--scores", str(SCORES),
            "--raw_dir", str(SOURCE_RUN / "inputs/raw"),
            "--relation_text_file", str(SOURCE_RUN / "inputs/raw/rel2text.json"),
            "--output_dir", str(out), "--total_k", "9", "--seed", str(seed),
            "--uniform_mix", str(FULL_SAMPLER["uniform_mix"]),
            "--structure_weight", str(FULL_SAMPLER["structure_weight"]),
            "--violation_weight", str(FULL_SAMPLER["violation_weight"]),
            "--temperature", str(FULL_SAMPLER["temperature"])]
    log = out / "builder.log"
    with log.open("w", encoding="utf-8") as stream:
        result = subprocess.run(argv, cwd=SOURCE_RUN / "code_snapshot", env=runtime_env(out),
                                stdout=stream, stderr=subprocess.STDOUT, text=True)
    require(result.returncode == 0, f"Full candidate-bank builder failed; see {log}")
    bank_path = out / "counterfactual_bank.jsonl"
    metadata = read_json(out / "metadata.json")
    require(metadata["rows_written"] == 3109 and metadata["rows_failed"] == 0,
            f"Full bank incomplete: {metadata}")
    require(metadata["requested_k"] == 9 and metadata["complete_for_requested_k"],
            "Full bank is not exact K=9")
    require(metadata["parameters"] == {**FULL_SAMPLER, "seed": seed},
            f"Full sampler parameters drifted: {metadata['parameters']}")
    wiring_path = out / "wiring.json"
    wiring = dict(read_json(FB_ASSETS / "k9/wiring.json"))
    wiring.update({
        "manifest": str(bank_path.resolve()), "manifest_sha256": sha256(bank_path),
        "parameters": metadata["parameters"], "seed": seed,
        "source_scores": str(SCORES.resolve()), "source_scores_sha256": sha256(SCORES),
    })
    dump_json(wiring_path, wiring)
    require(read_json(wiring_path)["manifest_sha256"] == sha256(bank_path), "Full bank wiring hash mismatch")
    validate_structure_counterfactual_manifest(load_counterfactual_manifest(bank_path), k=9)
    return {"bank_sha256": sha256(bank_path), "metadata_sha256": sha256(out / "metadata.json"),
            "rows": metadata["rows_written"], "parameters": metadata["parameters"]}


def verify_seed2026_replay() -> dict:
    temp = ROOT_RUN / "seed2026_replay"
    if temp.exists():
        shutil.rmtree(temp)
    full = build_full_bank(2026, temp / "full")
    require(full["bank_sha256"] == sha256(FULL_2026), "seed-2026 Full sampler does not replay exactly")
    random = make_random_bank(SCORES, SOURCE_RUN / "inputs/raw", SOURCE_RUN / "inputs",
                              temp / "random", 2026)
    existing_random = SOURCE_RUN / "bank/random9.jsonl"
    require(random["candidate_file_sha256"] == sha256(existing_random),
            "seed-2026 Random-9 sampler does not replay exactly")
    shutil.rmtree(temp)
    return {"full_bank_exact_replay": True, "full_bank_sha256": full["bank_sha256"],
            "random9_bank_exact_replay": True, "random9_bank_sha256": random["candidate_file_sha256"]}


def prepare_campaign() -> dict:
    ROOT_RUN.mkdir(parents=True, exist_ok=True)
    campaign = ROOT_RUN / "campaign_contract.json"
    if campaign.exists():
        return read_json(campaign)
    source = verify_source()
    replay = verify_seed2026_replay()
    baseline = read_json(SOURCE_RUN / "reference/run_config.json")
    for seed in SEEDS:
        bank_root = ROOT_RUN / "banks" / f"seed{seed}"
        build_full_bank(seed, bank_root / "full")
        make_random_bank(SCORES, SOURCE_RUN / "inputs/raw", SOURCE_RUN / "inputs",
                         bank_root / "random9", seed)
        for arm in ARMS:
            run = ROOT_RUN / f"seed{seed}_{arm}"
            run.mkdir(parents=True, exist_ok=True)
            for name, target in (("inputs", SOURCE_RUN / "inputs"),
                                 ("code_snapshot", SOURCE_RUN / "code_snapshot")):
                link = run / name
                if not link.exists():
                    link.symlink_to(target, target_is_directory=True)
            bank_target = bank_root / ("random9" if arm == "random9" else "full")
            bank_link = run / "bank"
            if not bank_link.exists():
                bank_link.symlink_to(bank_target, target_is_directory=True)
            ref = dict(baseline)
            ref.update({"seed": seed, "output_dir": str(run / "training"),
                        "s1_adapter": str(run / "inputs/stage1_adapter"),
                        "input_file": str(run / "inputs/task.json"),
                        "raw_dir": str(run / "inputs/raw"),
                        "eval_file": str(run / "inputs/validation.json"),
                        "relation_eligibility": str(run / "inputs/relation_eligibility.json")})
            if arm == "generation_only":
                ref["lambda_candidate"] = 0.0
            run_ref = run / "reference/run_config.json"
            dump_json(run_ref, ref)
            bank_file = bank_link / ("random9.jsonl" if arm == "random9" else "counterfactual_bank.jsonl")
            cmd = training_command(str(PYTHON), run / "code_snapshot" / HNG_REL / "scripts/train_listed_contrastive.py",
                                   ref, inputs=run / "inputs", bank=bank_file,
                                   output=run / "training", model_cache=MODEL_CACHE)
            cmd[cmd.index("--save_total_limit") + 1] = "1"
            if arm != "random9":
                for name in ("--listed_negative_source", "--negative_sampling_mode"):
                    cmd[cmd.index(name) + 1] = "structure_counterfactual"
                cmd[cmd.index("--random_manifest")] = "--counterfactual_manifest"
                cmd += ["--counterfactual_metadata", str(bank_link / "metadata.json")]
                for name, value in FULL_SAMPLER.items():
                    cmd += ["--counterfactual_" + name, str(value)]
            if arm == "generation_only":
                cmd[cmd.index("--lambda_candidate") + 1] = "0.0"
            eval_cmd = [str(PYTHON), str(run / "code_snapshot" / HNG_REL / "scripts/evaluate_adapter.py"),
                        "--adapter", str(run / "training/listed/adapter"),
                        "--eval_file", str(run / "inputs/test.json"),
                        "--output_dir", str(run / "evaluation/test"), "--model_name", "qwen-7b",
                        "--model_cache_dir", str(MODEL_CACHE), "--dtype", "bfloat16",
                        "--gen_max_length", "32", "--progress_every", "100", "--resume",
                        "--label", f"fb15k237_2_{arm}_seed{seed}_fixed32_test"]
            bank_meta = read_json(bank_link / ("wiring.json" if arm == "random9" else "metadata.json"))
            contract = {
                "schema": "fb15k237-2-three-arm-seed-expansion-v1", "created_at": now(),
                "seed": seed, "arm": arm, "dataset": "fb15k237_2", "model": "Qwen2.5-7B-Instruct",
                "n_test": 10000, "optimizer_steps": 32, "scheduler_steps": 120, "k": 9,
                "lambda_candidate": ref["lambda_candidate"], "shared_inputs": str(SOURCE_RUN / "inputs"),
                "shared_code_snapshot": str(SOURCE_RUN / "code_snapshot"),
                "source_contract_sha256": source["source_contract_sha256"],
                "stage1_adapter_sha256": source["stage1_adapter_sha256"],
                "B1_scores_sha256": source["B1_scores_sha256"],
                "test_sha256": source["test_sha256"], "candidate_bank": str(bank_file),
                "candidate_bank_sha256": sha256(bank_file), "candidate_bank_metadata": bank_meta,
                "run_config": ref, "training_argv": cmd, "evaluation_argv": eval_cmd,
                "checkpoint_policy": "save_total_limit=1; retain step-32 trainer state/history and final adapter; remove optimizer checkpoint only after test audit",
                "storage_policy": "shared read-only symlinks for Stage-1/data/code; no model/cache copy; run outputs on /home",
                "status": "prepared",
            }
            dump_json(run / "contract.json", contract)
            dump_json(run / "status.json", {"stage": "prepared", "status": "ready", "at": now()})
    campaign_data = {
        "schema": "fb15k237-2-three-arm-seed-expansion-campaign-v1", "created_at": now(),
        "campaign_root": str(ROOT_RUN), "repository_root": str(ROOT), "source": source,
        "seed2026_replay": replay, "seeds": list(SEEDS), "arms": list(ARMS),
        "protocol": {"optimizer_steps": 32, "scheduler_steps": 120, "test_count": 10000,
                     "reuse_stage1": True, "reuse_B1_scores": True,
                     "reuse_model_cache": True, "only_seed_and_candidate_sampling_change": True,
                     "fourth_frequency_matched_arm_included": False},
        "runs": [str(ROOT_RUN / f"seed{s}_{arm}") for s in SEEDS for arm in ARMS],
        "status": "prepared",
    }
    dump_json(campaign, campaign_data)
    return campaign_data


def preflight(run: Path) -> None:
    contract = read_json(run / "contract.json")
    if (run / "checks/cli.json").is_file():
        require(read_json(run / "checks/cli.json")["listed_qa"] == 3109,
                f"saved CLI preflight invalid: {run.name}")
        return
    (run / "checks").mkdir(exist_ok=True)
    plan = run / "execution_plan.json"
    dump_json(plan, {"training_argv": contract["training_argv"]})
    program = (
        "import json,sys; from pathlib import Path; import train_listed_contrastive as t; "
        "from hard_negative_grip.matched_control import read_json,write_json,parameter_diff; "
        "argv=read_json(Path(sys.argv[1]))['training_argv']; sys.argv=argv[1:]; "
        "args=t.parse_args(); assets=t.resolve_training_assets(args); "
        "t.write_run_config(Path(args.output_dir),args); "
        "ref=read_json(Path(args.output_dir).parent/'reference/run_config.json'); "
        "actual=read_json(Path(args.output_dir)/'run_config.json'); "
        "diff=parameter_diff(ref,actual); "
        "write_json(Path(args.output_dir).parent/'checks/cli.json', "
        "{'n_qa':len(assets[2]),'listed_qa':sum(bool(x['listed_relations']) for x in assets[3]),"
        "'model_loaded':False,'matched_fields':len(diff)})"
    )
    argv = [str(PYTHON), "-c", program, str(plan)]
    log = run / "logs/preflight.log"
    log.parent.mkdir(exist_ok=True)
    with log.open("w", encoding="utf-8") as stream:
        result = subprocess.run(argv, cwd=SOURCE_RUN / "code_snapshot", env=runtime_env(run),
                                stdout=stream, stderr=subprocess.STDOUT, text=True)
    require(result.returncode == 0, f"CLI preflight failed for {run.name}; see {log}")
    checked = read_json(run / "checks/cli.json")
    require(checked["n_qa"] == 12136 and checked["listed_qa"] == 3109 and not checked["model_loaded"],
            f"CLI preflight cohort mismatch for {run.name}: {checked}")
    actual = read_json(run / "training/run_config.json")
    if contract["arm"] == "random9":
        require(actual["listed_negative_source"] == "frozen_random" and
                actual["negative_sampling_mode"] == "random", "Random-9 CLI resolved wrong source")
    else:
        require(actual["listed_negative_source"] == "structure_counterfactual" and
                actual["negative_sampling_mode"] == "structure_counterfactual", "Full CLI resolved wrong source")
        require(actual["counterfactual_sampling"] == FULL_SAMPLER, "Full sampler params differ")
    require(actual["seed"] == contract["seed"] and actual["lambda_candidate"] == contract["lambda_candidate"],
            "seed or candidate loss coefficient drifted")


def disk_guard(enforce: bool = True) -> dict:
    info = {}
    for label, path, min_gib in (("home", Path("/home"), 50), ("c", Path("/mnt/c"), 15),
                                 ("e", Path("/mnt/e"), 3)):
        free = shutil.disk_usage(path).free
        reserve_ok = free >= min_gib * 1024**3
        info[label] = {"free_bytes": free, "free_gib": round(free / 1024**3, 2),
                       "minimum_gib": min_gib, "reserve_ok": reserve_ok}
        if enforce:
            require(reserve_ok, f"disk reserve guard failed for {label}: {info[label]}")
    return info


def execute(run: Path, stage: str, argv: list[str]) -> None:
    disk_guard()
    gpu = capture(["nvidia-smi", "--query-compute-apps=pid,process_name,used_memory", "--format=csv,noheader"])
    if stage == "train":
        active = [line for line in gpu.get("stdout", "").splitlines() if line.strip()]
        require(not active, f"another compute process is using the GPU: {active}")
    log_dir = run / "logs"
    log_dir.mkdir(exist_ok=True)
    log = log_dir / f"{stage}.log"
    started = time.monotonic()
    dump_json(run / "status.json", {"stage": stage, "status": "running", "at": now(), "log": str(log)})
    append_event(run / "events.jsonl", {"stage": stage, "status": "running", "argv": argv})
    with log.open("w", encoding="utf-8") as stream:
        stream.write(json.dumps({"at": now(), "argv": argv}, ensure_ascii=False) + "\n")
        stream.flush()
        process = subprocess.Popen(argv, cwd=SOURCE_RUN / "code_snapshot", env=runtime_env(run),
                                   stdout=stream, stderr=subprocess.STDOUT)
        while process.poll() is None:
            time.sleep(60)
            elapsed = round(time.monotonic() - started, 1)
            resources = {"at": now(), "stage": stage, "pid": process.pid,
                         "elapsed_seconds": elapsed, "disk": disk_guard(enforce=False),
                         "gpu": capture(["nvidia-smi", "--query-gpu=memory.used,utilization.gpu,power.draw",
                                         "--format=csv,noheader"])}
            append_event(run / "resources.jsonl", resources)
            low_reserve = [name for name, value in resources["disk"].items() if not value["reserve_ok"]]
            if low_reserve:
                print(f"DISK RESERVE WARNING [{run.name}]: below minimum on {low_reserve}; "
                      "current stage remains monitored", flush=True)
            if elapsed >= 3600 and int(elapsed) % 3600 < 70:
                print(f"[{run.name}] {stage}: {elapsed/3600:.1f} h; GPU={resources['gpu'].get('stdout')}; free={resources['disk']}", flush=True)
        code = process.returncode
    elapsed = round(time.monotonic() - started, 1)
    append_event(run / "events.jsonl", {"stage": stage, "status": "completed" if code == 0 else "failed",
                                        "returncode": code, "elapsed_seconds": elapsed, "log": str(log)})
    if code != 0:
        dump_json(run / "status.json", {"stage": stage, "status": "failed", "returncode": code,
                                         "elapsed_seconds": elapsed, "log": str(log), "at": now()})
        raise RuntimeError(f"{stage} failed for {run.name} (exit {code}); see {log}")
    dump_json(run / "status.json", {"stage": stage, "status": "completed", "elapsed_seconds": elapsed,
                                     "log": str(log), "at": now()})


def trainer_state(run: Path) -> tuple[Path, dict]:
    candidates = sorted((run / "training/trainer_listed").glob("checkpoint-*/trainer_state.json"),
                        key=lambda p: int(p.parent.name.rsplit("-", 1)[-1]))
    require(bool(candidates), f"no Trainer checkpoint found for {run.name}")
    path = candidates[-1]
    state = read_json(path)
    require(state.get("global_step") == 32 and state.get("max_steps") == 120,
            f"optimizer/scheduler budget mismatch in {run.name}: {state.get('global_step')}/{state.get('max_steps')}")
    return path, state


def validate_training(run: Path) -> dict:
    contract = read_json(run / "contract.json")
    if (run / "training/trainer_listed").exists():
        state_path, state = trainer_state(run)
    else:
        state_path = run / "evidence/trainer_state_step32.json"
        require(state_path.is_file(), f"step-32 Trainer state missing for {run.name}")
        state = read_json(state_path)
        require(state.get("global_step") == 32 and state.get("max_steps") == 120,
                f"saved optimizer/scheduler budget mismatch in {run.name}")
    adapter = run / "training/listed/adapter"
    metadata_path = adapter / "run_metadata.json"
    require(metadata_path.is_file() and (adapter / "adapter_model.safetensors").is_file(),
            f"final adapter incomplete in {run.name}")
    metadata = read_json(metadata_path)
    require(metadata.get("trainer_global_step") == 32 and metadata.get("trainer_max_steps") == 120,
            f"adapter metadata budget mismatch in {run.name}")
    actual = read_json(run / "training/run_config.json")
    parameter_diff(read_json(run / "reference/run_config.json"), actual)
    require(actual["seed"] == contract["seed"] and actual["lambda_candidate"] == contract["lambda_candidate"],
            f"training config seed/lambda mismatch in {run.name}")
    require(sha256(Path(contract["candidate_bank"])) == contract["candidate_bank_sha256"],
            f"candidate bank changed during training in {run.name}")
    evidence = run / "evidence"
    evidence.mkdir(exist_ok=True)
    shutil.copy2(state_path, evidence / "trainer_state_step32.json")
    history = state.get("log_history", [])
    require(history and max(int(r.get("step", 0)) for r in history) >= 32,
            f"training log history does not reach step 32 for {run.name}")
    fields = sorted({key for row in history for key in row})
    write_csv(evidence / "training_history.csv", [{key: row.get(key, "") for key in fields} for row in history])
    dump_json(evidence / "training_validation.json", {
        "status": "passed", "seed": contract["seed"], "arm": contract["arm"],
        "optimizer_steps": state["global_step"], "scheduler_steps": state["max_steps"],
        "lambda_candidate": actual["lambda_candidate"],
        "run_config_sha256": sha256(run / "training/run_config.json"),
        "adapter_config_sha256": sha256(adapter / "adapter_config.json"),
        "adapter_weights_sha256": sha256(adapter / "adapter_model.safetensors"),
        "trainer_state_sha256": sha256(state_path), "training_history_rows": len(history),
    })
    return {"step": state["global_step"], "scheduler_max_steps": state["max_steps"],
            "adapter_sha256": sha256(adapter / "adapter_model.safetensors"),
            "state_sha256": sha256(state_path)}


def evaluate_run(run: Path) -> dict:
    contract = read_json(run / "contract.json")
    evaluation = run / "evaluation/test"
    if not (evaluation / "summary.json").is_file():
        execute(run, "evaluate_test", contract["evaluation_argv"])
    summary = read_json(evaluation / "summary.json")
    rows = jsonl(evaluation / "predictions.jsonl")
    samples = eval_samples(load_graph_record(run / "inputs/test.json"))
    from importlib.util import spec_from_file_location, module_from_spec
    utils_path = run / "code_snapshot" / BASE_REL / "evaluation/utils.py"
    spec = spec_from_file_location("multiseed_normalize", utils_path)
    utils = module_from_spec(spec)
    spec.loader.exec_module(utils)
    verified = audit_predictions(rows, samples, utils.normalize_answer)
    correct = sum(int(r["correct"]) for r in verified.values())
    test_summary = summary.get("test", summary)
    summary_count = summary.get("count", test_summary.get("count"))
    summary_em = summary.get("em", test_summary.get("em"))
    require(summary_count == 10000 and len(verified) == 10000,
            f"test prediction count mismatch for {run.name}")
    require(abs(float(summary_em) - correct / 10000) < 1e-12,
            f"test summary/rows disagree for {run.name}")
    result = {
        "status": "completed", "seed": contract["seed"], "arm": contract["arm"],
        "n": 10000, "correct": correct, "direct_em_percent": correct / 100.0,
        "summary_em_percent": float(summary_em) * 100,
        "prediction_sha256": sha256(evaluation / "predictions.jsonl"),
        "reuse_identity_sha256": sha256(evaluation / "reuse_identity.json"),
        "adapter_sha256": sha256(run / "training/listed/adapter/adapter_model.safetensors"),
        "test_sha256": sha256(run / "inputs/test.json"),
    }
    dump_json(run / "evidence/test_validation.json", result)
    dump_json(run / "metrics.json", result)
    return result


def cleanup_optimizer_checkpoint(run: Path) -> dict:
    checkpoint_root = run / "training/trainer_listed"
    if not checkpoint_root.exists():
        return {"status": "already_removed"}
    checkpoints = list(checkpoint_root.glob("checkpoint-*"))
    require(len(checkpoints) == 1 and checkpoints[0].name == "checkpoint-32",
            f"unexpected checkpoint retention in {run.name}: {[p.name for p in checkpoints]}")
    require((run / "evidence/trainer_state_step32.json").is_file() and
            (run / "evidence/test_validation.json").is_file(),
            "refusing to remove optimizer checkpoint before train/test evidence is complete")
    size = sum(p.stat().st_size for p in checkpoints[0].rglob("*") if p.is_file())
    shutil.rmtree(checkpoint_root)
    record = {"status": "removed_after_verified_test", "checkpoint_bytes_released": size,
              "reason": "optimizer checkpoint not required for paper reporting; step-32 trainer state/history and final adapter retained"}
    dump_json(run / "evidence/checkpoint_cleanup.json", record)
    return record


def run_one(run: Path) -> dict:
    status = read_json(run / "status.json")
    if status.get("status") == "completed" and (run / "metrics.json").is_file():
        return read_json(run / "metrics.json")
    preflight(run)
    training = run / "training/listed/adapter/run_metadata.json"
    if not training.is_file():
        execute(run, "train", read_json(run / "contract.json")["training_argv"])
    train_evidence = validate_training(run)
    dump_json(run / "status.json", {"stage": "training_verified", "status": "running", "at": now(),
                                     "training": train_evidence})
    result = evaluate_run(run)
    cleanup = cleanup_optimizer_checkpoint(run)
    final = {**result, "training": train_evidence, "checkpoint_cleanup": cleanup,
             "status": "completed", "completed_at": now()}
    dump_json(run / "metrics.json", final)
    dump_json(run / "status.json", {"stage": "completed", "status": "completed", "at": now(),
                                     "metrics": final})
    append_event(run / "events.jsonl", {"stage": "run", "status": "completed", "metrics": final})
    print(f"COMPLETED {run.name}: {final['correct']}/10000 = {final['direct_em_percent']:.2f}%", flush=True)
    return final


def verify_seed2026_baselines() -> dict:
    full = SOURCE_RUN / "reference/predictions.jsonl"
    random = SOURCE_RUN / "evaluation/test/predictions.jsonl"
    generation = Path("/home/kieran/grip-cu-runs/sccl_review_followup_20261126/qwen_fb_generation_only/direct/predictions.jsonl")
    if not generation.is_file():
        generation = Path("/home/kieran/grip-cu-runs/sccl_review_followup_20261126/qwen_fb_generation_only/test/predictions.jsonl")
    if not generation.is_file():
        generation = Path("/home/kieran/grip-cu-runs/sccl_review_followup_20261126/qwen_fb_generation_only/evaluation/test/predictions.jsonl")
    require(full.is_file() and random.is_file() and generation.is_file(),
            "one of the audited seed-2026 prediction sources is missing")
    return {"full": full, "random9": random, "generation_only": generation}


def audited_metrics(prediction_path: Path, eval_path: Path) -> tuple[dict, dict]:
    rows = jsonl(prediction_path)
    samples = eval_samples(load_graph_record(eval_path))
    utils_path = SOURCE_RUN / "code_snapshot/13_base_method/grip-exp/evaluation/utils.py"
    from importlib.util import spec_from_file_location, module_from_spec
    spec = spec_from_file_location("multiseed_normalize_" + str(abs(hash(prediction_path))), utils_path)
    utils = module_from_spec(spec)
    spec.loader.exec_module(utils)
    verified = audit_predictions(rows, samples, utils.normalize_answer)
    correct = sum(int(r["correct"]) for r in verified.values())
    return {"n": len(verified), "correct": correct, "direct_em_percent": 100 * correct / len(verified),
            "prediction_sha256": sha256(prediction_path)}, verified


def paired_counts(left: dict, right: dict) -> dict:
    require(left.keys() == right.keys(), "paired prediction IDs differ")
    both_correct = rescue = regression = both_wrong = 0
    for qid in left:
        l, r = bool(left[qid]["correct"]), bool(right[qid]["correct"])
        if l and r: both_correct += 1
        elif l and not r: rescue += 1
        elif not l and r: regression += 1
        else: both_wrong += 1
    return {"both_correct": both_correct, "left_only_correct": rescue,
            "right_only_correct": regression, "both_wrong": both_wrong,
            "net_correct_left_minus_right": rescue - regression}


def make_archive() -> dict:
    ARTIFACTS.mkdir(parents=True, exist_ok=True)
    result_rows = []
    prediction_maps = {}
    prediction_paths = {}
    source_2026 = verify_seed2026_baselines()
    eval_path = SOURCE_RUN / "inputs/test.json"
    for arm, path in source_2026.items():
        metric, prediction_maps[(2026, arm)] = audited_metrics(path, eval_path)
        prediction_paths[(2026, arm)] = path
        result_rows.append({"seed": 2026, "arm": arm, **metric, "run_dir": str(path.parent)})
    for seed in SEEDS:
        for arm in ARMS:
            run = ROOT_RUN / f"seed{seed}_{arm}"
            status = read_json(run / "status.json")
            require(status.get("status") == "completed", f"incomplete run: {run}")
            predictions = run / "evaluation/test/predictions.jsonl"
            metric, pred_map = audited_metrics(predictions, eval_path)
            prediction_maps[(seed, arm)] = pred_map
            prediction_paths[(seed, arm)] = predictions
            result_rows.append({"seed": seed, "arm": arm, **metric, "run_dir": str(run)})

    write_csv(ARTIFACTS / "metrics_by_seed.csv", result_rows)
    paired = []
    for seed in (2026, *SEEDS):
        for comparator in ("random9", "generation_only"):
            full_row = next(row for row in result_rows if row["seed"] == seed and row["arm"] == "full")
            base_row = next(row for row in result_rows if row["seed"] == seed and row["arm"] == comparator)
            counts = paired_counts(prediction_maps[(seed, "full")], prediction_maps[(seed, comparator)])
            paired.append({"seed": seed, "comparison": f"full_minus_{comparator}",
                           "full_em_percent": full_row["direct_em_percent"],
                           "comparator_em_percent": base_row["direct_em_percent"],
                           "delta_pp": full_row["direct_em_percent"] - base_row["direct_em_percent"],
                           **counts})
    write_csv(ARTIFACTS / "paired_deltas_by_seed.csv", paired)
    summaries = []
    for arm in ARMS:
        vals = [row["direct_em_percent"] for row in result_rows if row["arm"] == arm]
        mean = sum(vals) / len(vals)
        sd = (sum((x - mean) ** 2 for x in vals) / (len(vals) - 1)) ** 0.5
        summaries.append({"arm": arm, "seeds": "2026;2027;2028", "mean_direct_em_percent": mean,
                          "sample_sd_pp": sd, "per_seed_em_percent": vals})
    write_csv(ARTIFACTS / "metrics_mean_sd.csv", summaries)

    pred_dir = ARTIFACTS / "predictions"
    pred_dir.mkdir(exist_ok=True)
    prediction_index = []
    for key, path in prediction_paths.items():
        seed, arm = key
        target = pred_dir / f"seed{seed}_{arm}.jsonl.gz"
        with path.open("rb") as source, target.open("wb") as raw_out:
            with gzip.GzipFile(filename="", mode="wb", fileobj=raw_out, compresslevel=6, mtime=0) as out:
                shutil.copyfileobj(source, out)
        prediction_index.append({"seed": seed, "arm": arm, "source": str(path),
                                 "source_sha256": sha256(path), "archive_file": str(target.relative_to(ARTIFACTS)),
                                 "archive_bytes": target.stat().st_size, "archive_sha256": sha256(target)})
    source = verify_source()
    manifest = {
        "schema": "fb15k237-2-three-arm-multiseed-results-v1", "created_at": now(),
        "campaign_contract": str(ROOT_RUN / "campaign_contract.json"),
        "campaign_contract_sha256": sha256(ROOT_RUN / "campaign_contract.json"),
        "protocol": {"model": "Qwen2.5-7B-Instruct", "dataset": "FB15K237-2", "test_n": 10000,
                     "seeds": [2026, 2027, 2028], "arms": list(ARMS), "steps": 32,
                     "scheduler_max_steps": 120, "K": 9,
                     "frequency_bin_matched_arm": "not included in this run"},
        "reused_inputs": source,
        "seed2026_sources": {arm: {"path": str(path), "sha256": sha256(path)}
                             for arm, path in source_2026.items()},
        "new_runs": [{"run_dir": str(ROOT_RUN / f"seed{s}_{arm}"),
                      "contract_sha256": sha256(ROOT_RUN / f"seed{s}_{arm}/contract.json"),
                      "metrics": read_json(ROOT_RUN / f"seed{s}_{arm}/metrics.json")}
                     for s in SEEDS for arm in ARMS],
        "prediction_files": prediction_index,
        "interpretation_limits": [
            "seed-2026 metrics are the pre-existing reference runs; seed 2027 and 2028 are new Stage-2 runs",
            "mean and sample SD describe only three fixed seeds and do not establish significance or equivalence",
            "all seeds use the same historically exposed 10,000-question test cohort",
            "this fixed-configuration seed expansion is not an equal-HPO-budget comparison",
            "no claim of an independent causal structural effect is made",
        ],
    }
    dump_json(ARTIFACTS / "result.json", {"rows": result_rows, "paired": paired, "summary": summaries,
                                           "manifest": manifest})
    dump_json(ARTIFACTS / "evidence_index.json", {
        "campaign_contract": str(ROOT_RUN / "campaign_contract.json"),
        "campaign_root": str(ROOT_RUN), "reused_sources": source,
        "metrics_csv": "metrics_by_seed.csv", "paired_csv": "paired_deltas_by_seed.csv",
        "prediction_archive_index": "result.json#manifest.prediction_files",
        "stage2_adapters_retained_in_run_root": True,
    })
    (ARTIFACTS / "RESULTS.md").write_text(render_results(result_rows, paired, summaries), encoding="utf-8")
    (ARTIFACTS / "table.tex").write_text(render_table(summaries), encoding="utf-8")
    archive = ARTIFACTS.with_suffix(".zip")
    if archive.exists():
        archive.unlink()
    shutil.make_archive(str(ARTIFACTS), "zip", root_dir=ARTIFACTS.parent, base_dir=ARTIFACTS.name)
    return manifest


def render_results(rows: list[dict], paired: list[dict], summaries: list[dict]) -> str:
    lines = ["# FB15K237-2 三组种子扩展结果", "",
             "Qwen2.5-7B，固定 Stage-1、数据、训练配置、K=9、32 个 Stage-2 optimizer steps；直接生成评测 10,000 题。",
             "seed 2027/2028 为新增运行；seed 2026 为已有结果。", "", "## 逐种子直接 EM", "",
             "| Seed | Full SC-CL-9 | Uniform Random-9 | Generation-only (λcand=0) |", "|---:|---:|---:|---:|"]
    for seed in (2026, *SEEDS):
        vals = {r["arm"]: r["direct_em_percent"] for r in rows if r["seed"] == seed}
        lines.append(f"| {seed} | {vals['full']:.2f}% | {vals['random9']:.2f}% | {vals['generation_only']:.2f}% |")
    lines += ["", "## 三种子描述性汇总", "",
              "| 组别 | 平均直接 EM | Seed 间样本 SD |", "|---|---:|---:|"]
    for row in summaries:
        lines.append(f"| {row['arm']} | {row['mean_direct_em_percent']:.2f}% | {row['sample_sd_pp']:.2f} pp |")
    lines += ["", "## Full 的逐种子配对差值", "",
              "| Seed | 对照 | ΔEM (pp) | Full 独有正确 | 对照独有正确 |", "|---:|---|---:|---:|---:|"]
    for row in paired:
        lines.append(f"| {row['seed']} | {row['comparison'].removeprefix('full_minus_')} | {row['delta_pp']:+.2f} | {row['left_only_correct']} | {row['right_only_correct']} |")
    lines += ["", "## 解释边界", "",
              "这是一组固定配置下的三种子结果；均值和样本 SD 仅描述三个 seed，不构成显著性或等效性结论。"
              "三个 seed 使用同一历史上已暴露的测试集。该实验没有等预算超参搜索，也不单独识别结构信号的因果收益。"
              "Full 诱导频率桶匹配组不在本次三组扩展中。", ""]
    return "\n".join(lines)


def render_table(summaries: list[dict]) -> str:
    vals = {row["arm"]: row for row in summaries}
    return ("\\begin{tabular}{lrr}\n\\toprule\n"
            "Method & Direct EM (mean, \\%) & Seed SD (pp) \\\\\n\\midrule\n"
            f"Full SC-CL-9 & {vals['full']['mean_direct_em_percent']:.2f} & {vals['full']['sample_sd_pp']:.2f} \\\\\n"
            f"Uniform Random-9 & {vals['random9']['mean_direct_em_percent']:.2f} & {vals['random9']['sample_sd_pp']:.2f} \\\\\n"
            f"Generation-only ($\\lambda_{{cand}}=0$) & {vals['generation_only']['mean_direct_em_percent']:.2f} & {vals['generation_only']['sample_sd_pp']:.2f} \\\\\n"
            "\\bottomrule\n\\end{tabular}\n")


def run_campaign() -> None:
    campaign = prepare_campaign()
    for run_text in campaign["runs"]:
        preflight(Path(run_text))
    campaign["preflight_completed_at"] = now()
    campaign["preflight_status"] = "all six CLI/data/bank configs passed; no model loaded"
    dump_json(ROOT_RUN / "campaign_contract.json", campaign)
    for run_text in campaign["runs"]:
        run = Path(run_text)
        status = read_json(run / "status.json")
        if status.get("status") == "completed" and (run / "metrics.json").is_file():
            print(f"ALREADY COMPLETED {run.name}: {read_json(run/'metrics.json')['direct_em_percent']:.2f}%", flush=True)
            continue
        print(f"START {run.name} at {now()}", flush=True)
        run_one(run)
    campaign["status"] = "completed"
    campaign["completed_at"] = now()
    dump_json(ROOT_RUN / "campaign_contract.json", campaign)
    manifest = make_archive()
    print(json.dumps({"status": "campaign_completed", "results": str(ARTIFACTS),
                      "new_runs": len(manifest["new_runs"]), "at": now()}, ensure_ascii=False), flush=True)


def status() -> None:
    states = []
    for seed in SEEDS:
        for arm in ARMS:
            run = ROOT_RUN / f"seed{seed}_{arm}"
            p = run / "status.json"
            states.append({"run": run.name, "status": read_json(p) if p.is_file() else {"status": "not_prepared"}})
    print(json.dumps({"runs": states, "disk": disk_guard()}, ensure_ascii=False, indent=2))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("prepare", "preflight", "run", "report", "status"), nargs="?", default="prepare")
    args = parser.parse_args()
    if Path(sys.executable).resolve() != PYTHON.resolve():
        raise SystemExit(f"use the project guardenv Python: {PYTHON}")
    if args.action == "prepare":
        data = prepare_campaign()
        print(json.dumps({"status": data["status"], "campaign_root": str(ROOT_RUN),
                          "seeds": data["seeds"], "arms": data["arms"]}, ensure_ascii=False))
    elif args.action == "preflight":
        data = prepare_campaign()
        for run_text in data["runs"]:
            preflight(Path(run_text))
            print(f"PREFLIGHT PASSED {Path(run_text).name}", flush=True)
    elif args.action == "run":
        run_campaign()
    elif args.action == "report":
        manifest = make_archive()
        print(json.dumps({"status": "reported", "new_runs": len(manifest["new_runs"]),
                          "artifacts": str(ARTIFACTS)}, ensure_ascii=False))
    else:
        status()


if __name__ == "__main__":
    main()
