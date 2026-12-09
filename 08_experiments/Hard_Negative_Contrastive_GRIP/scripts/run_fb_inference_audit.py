#!/usr/bin/env python3
"""Resumable pure-inference campaign for FB15K237-2 follow-up audits."""

from __future__ import annotations

import fcntl
import argparse
import hashlib
import json
import os
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
FOLLOWUP = ROOT / "08_experiments" / "Hard_Negative_Contrastive_GRIP"
EVALUATOR = FOLLOWUP / "scripts" / "evaluate_decoding_modes.py"
PYTHON = Path("/home/kieran/miniconda3/envs/guardenv/bin/python")
MODEL_CACHE = Path("/mnt/e/GRIP-CU/model_cache")
EVAL_FILE = Path("/home/kieran/grip-cu-runs/fb_random9_control_20261105_seed2026/inputs/test.json")
RUN_ROOT = Path(os.environ.get(
    "FB_INFERENCE_AUDIT_ROOT", "/home/kieran/grip-cu-runs/fb_inference_audit_20261207"
))
EXPECTED_COUNT = 10000


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def adapter_specs() -> list[dict]:
    phase1_root = Path("/home/kieran/grip-cu-runs/fb_phase1_followups_20261203")
    seed_root = Path("/home/kieran/grip-cu-runs/fb_three_arm_multiseed_20261201")
    specs = [
        {"group": "phase1", "seed": 2026, "arm": "tf_cl", "adapter": phase1_root / "tf_cl_seed2026/training/listed/adapter", "modes": ["trie", "rerank"]},
        {"group": "phase1", "seed": 2026, "arm": "simpo_listwise", "adapter": phase1_root / "simpo_listwise_seed2026/training/listed/adapter", "modes": ["trie", "rerank"]},
        {"group": "phase1", "seed": 2026, "arm": "hard_pairwise_simpo", "adapter": phase1_root / "hard_pairwise_simpo_seed2026/training/listed/adapter", "modes": ["trie", "rerank"]},
        {"group": "phase1", "seed": 2026, "arm": "coarse_m30", "adapter": phase1_root / "coarse_m30_seed2026/training/listed/adapter", "modes": ["trie"]},
        {"group": "multiseed", "seed": 2026, "arm": "full", "adapter": Path("/home/kieran/grip-cu-runs/paper_retained/completion_20261104/fb15k237_2/adapter"), "modes": ["trie", "rerank"]},
        {"group": "multiseed", "seed": 2026, "arm": "random9", "adapter": Path("/home/kieran/grip-cu-runs/fb_random9_control_20261105_seed2026/training/listed/adapter"), "modes": ["trie", "rerank"]},
        {"group": "multiseed", "seed": 2026, "arm": "generation_only", "adapter": Path("/mnt/e/GRIP-CU/artifacts/sccl_review_followup_20261126/fb_generation_only/listed/adapter"), "modes": ["trie", "rerank"]},
    ]
    for seed in (2027, 2028):
        for arm in ("full", "random9", "generation_only"):
            specs.append({
                "group": "multiseed", "seed": seed, "arm": arm,
                "adapter": seed_root / f"seed{seed}_{arm}/training/listed/adapter",
                "modes": ["trie", "rerank"],
            })
    return specs


def atomic_json(path: Path, value: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(path.suffix + ".tmp")
    temp.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    temp.replace(path)


def read_json(path: Path) -> dict:
    with path.open(encoding="utf-8") as stream:
        return json.load(stream)


def build_jobs() -> list[dict]:
    jobs = []
    for spec in adapter_specs():
        adapter = spec["adapter"].resolve()
        if not (adapter / "adapter_config.json").is_file() or not (adapter / "adapter_model.safetensors").is_file():
            raise FileNotFoundError(f"adapter is incomplete: {adapter}")
        adapter_hashes = {
            name: sha256_file(adapter / name)
            for name in ("adapter_config.json", "adapter_model.safetensors")
        }
        for mode in spec["modes"]:
            group_name = f"{spec['group']}/{spec['seed']}_{spec['arm']}"
            output = RUN_ROOT / group_name / mode
            identity = {
                "model_name": "qwen-7b",
                "adapter_dir": str(adapter),
                "adapter_sha256": adapter_hashes,
                "eval_file": str(EVAL_FILE.resolve()),
                "mode": mode,
                "max_new_tokens": 32,
                "generation_batch_size": 2,
                "candidate_batch_size": 2,
                "seed": 2026,
                "expected_count": EXPECTED_COUNT,
            }
            jobs.append({
                **{key: spec[key] for key in ("group", "seed", "arm")},
                "adapter_dir": str(adapter),
                "mode": mode,
                "output_dir": str(output),
                "identity": identity,
                "summary_path": str(output / "summary.json"),
                "predictions_path": str(output / "predictions.jsonl"),
                "identity_path": str(output / "identity.json"),
                "log_path": str(output / "campaign.log"),
            })
    return jobs


def is_complete(job: dict) -> bool:
    summary_path = Path(job["summary_path"])
    predictions_path = Path(job["predictions_path"])
    identity_path = Path(job["identity_path"])
    if not (summary_path.is_file() and predictions_path.is_file() and identity_path.is_file()):
        return False
    if read_json(identity_path) != job["identity"]:
        raise ValueError(f"existing identity differs for {job['group']} seed{job['seed']} {job['arm']} {job['mode']}")
    summary = read_json(summary_path)
    if int(summary.get("count", -1)) != EXPECTED_COUNT:
        return False
    with predictions_path.open(encoding="utf-8") as stream:
        row_count = sum(1 for line in stream if line.strip())
    return row_count == EXPECTED_COUNT


def update_status(status: dict, status_path: Path) -> None:
    status["updated_at_utc"] = utc_now()
    status["completed_jobs"] = sum(job.get("status") == "completed" for job in status["jobs"])
    status["running_job"] = next((job["job_id"] for job in status["jobs"] if job.get("status") == "running"), None)
    status["status"] = "completed" if status["completed_jobs"] == len(status["jobs"]) else "running"
    atomic_json(status_path, status)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--preflight-only", action="store_true",
                        help="verify the 25 adapters and print the job matrix without launching inference")
    args = parser.parse_args()
    RUN_ROOT.mkdir(parents=True, exist_ok=True)
    lock_path = RUN_ROOT / ".runner.lock"
    lock = lock_path.open("a+")
    try:
        fcntl.flock(lock.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        print("another inference audit runner already holds the campaign lock", flush=True)
        return 0

    if not PYTHON.is_file() or not EVALUATOR.is_file() or not EVAL_FILE.is_file():
        raise FileNotFoundError("registered Python, evaluator script, or test file is missing")
    jobs = build_jobs()
    if len(jobs) != 25:
        raise AssertionError(f"expected 25 inference jobs, found {len(jobs)}")
    for job in jobs:
        job["job_id"] = f"{job['group']}/seed{job['seed']}_{job['arm']}/{job['mode']}"
    if args.preflight_only:
        print(json.dumps({
            "status": "preflight_pass",
            "job_count": len(jobs),
            "phase1_jobs": sum(job["group"] == "phase1" for job in jobs),
            "multiseed_jobs": sum(job["group"] == "multiseed" for job in jobs),
            "question_count_per_job": EXPECTED_COUNT,
            "jobs": [{"job_id": job["job_id"], "adapter_dir": job["adapter_dir"],
                      "adapter_sha256": job["identity"]["adapter_sha256"],
                      "mode": job["mode"]} for job in jobs],
        }, ensure_ascii=False, indent=2))
        return 0
    status_path = RUN_ROOT / "campaign_status.json"
    if status_path.exists():
        status = read_json(status_path)
        if status.get("schema") != "fb-inference-audit-v1" or status.get("job_ids") != [j["job_id"] for j in jobs]:
            raise ValueError("existing campaign status does not match the current job matrix")
    else:
        status = {
            "schema": "fb-inference-audit-v1",
            "status": "running",
            "created_at_utc": utc_now(),
            "repository_root": str(ROOT),
            "project_python": str(PYTHON),
            "model_cache": str(MODEL_CACHE),
            "eval_file": str(EVAL_FILE),
            "expected_questions_per_job": EXPECTED_COUNT,
            "job_ids": [f"{j['group']}/seed{j['seed']}_{j['arm']}/{j['mode']}" for j in jobs],
            "jobs": [],
        }
    existing_by_id = {job["job_id"]: job for job in status.get("jobs", [])}
    normalized_jobs = []
    for job in jobs:
        job["job_id"] = f"{job['group']}/seed{job['seed']}_{job['arm']}/{job['mode']}"
        prior = existing_by_id.get(job["job_id"], {})
        job["status"] = "completed" if is_complete(job) else prior.get("status", "pending")
        job["started_at_utc"] = prior.get("started_at_utc")
        job["completed_at_utc"] = prior.get("completed_at_utc") if job["status"] == "completed" else None
        job["last_exit_code"] = prior.get("last_exit_code")
        normalized_jobs.append(job)
    status["jobs"] = normalized_jobs
    update_status(status, status_path)

    env = os.environ.copy()
    pythonpaths = [
        str(ROOT / "13_base_method" / "grip-exp"),
        str(FOLLOWUP / "src"),
        str(ROOT),
    ]
    if env.get("PYTHONPATH"):
        pythonpaths.append(env["PYTHONPATH"])
    env["PYTHONPATH"] = os.pathsep.join(pythonpaths)
    env["PYTHONUNBUFFERED"] = "1"
    env["TOKENIZERS_PARALLELISM"] = "false"

    for job in status["jobs"]:
        if is_complete(job):
            job["status"] = "completed"
            job["completed_at_utc"] = job.get("completed_at_utc") or read_json(Path(job["summary_path"])).get("at", utc_now())
            update_status(status, status_path)
            continue
        job["status"] = "running"
        job["started_at_utc"] = utc_now()
        job["last_error"] = None
        update_status(status, status_path)
        Path(job["output_dir"]).mkdir(parents=True, exist_ok=True)
        command = [
            str(PYTHON), str(EVALUATOR),
            "--adapter-dir", job["adapter_dir"],
            "--model-name", "qwen-7b",
            "--model-cache-dir", str(MODEL_CACHE),
            "--eval-file", str(EVAL_FILE),
            "--output-dir", job["output_dir"],
            "--mode", job["mode"],
            "--max-new-tokens", "32",
            "--generation-batch-size", "2",
            "--candidate-batch-size", "2",
            "--seed", "2026",
        ]
        print(f"[campaign] starting {job['job_id']}", flush=True)
        with Path(job["log_path"]).open("a", encoding="utf-8") as log:
            log.write(f"\n[campaign_start_utc={utc_now()}] {json.dumps(command,ensure_ascii=False)}\n")
            log.flush()
            process = subprocess.Popen(command, cwd=str(ROOT), env=env, stdout=log, stderr=subprocess.STDOUT)
            exit_code = process.wait()
        job["last_exit_code"] = exit_code
        if exit_code != 0:
            job["status"] = "failed"
            job["last_error"] = f"evaluator exited with status {exit_code}; rerun resumes from fsynced predictions"
            update_status(status, status_path)
            print(f"[campaign] failed {job['job_id']} exit={exit_code}", flush=True)
            return exit_code
        if not is_complete(job):
            job["status"] = "failed"
            job["last_error"] = "evaluator exited successfully but output did not contain 10,000 verified rows"
            update_status(status, status_path)
            return 2
        summary = read_json(Path(job["summary_path"]))
        job["status"] = "completed"
        job["completed_at_utc"] = summary.get("at", utc_now())
        job["metrics"] = {
            key: summary.get(key) for key in (
                "count", "correct", "em_percent", "in_list_percent",
                "rerank_h1_percent", "rerank_mrr_percent", "rerank_h3_percent",
                "mean_gold_vs_best_negative_margin", "mean_seconds_per_question",
                "total_decode_seconds", "wall_seconds_including_load_and_io",
                "rerank_scored_continuations", "adapter_sha256",
            ) if key in summary
        }
        update_status(status, status_path)
        print(f"[campaign] completed {job['job_id']} metrics={json.dumps(job['metrics'])}", flush=True)

    status["status"] = "completed"
    status["completed_at_utc"] = utc_now()
    update_status(status, status_path)
    print(f"[campaign] all {len(status['jobs'])} jobs completed", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
