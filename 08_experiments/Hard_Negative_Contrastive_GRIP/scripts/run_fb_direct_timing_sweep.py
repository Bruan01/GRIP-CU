#!/home/kieran/miniconda3/envs/guardenv/bin/python
"""Run full-cohort unconstrained decoding benchmarks for the FB15K237-2 adapters."""

from __future__ import annotations

import hashlib
import json
import os
import subprocess
from datetime import datetime, timezone
from pathlib import Path


ROOT = Path(__file__).resolve().parents[3]
SCRIPT = Path(__file__).with_name("evaluate_decoding_modes.py")
PYTHON = Path("/home/kieran/miniconda3/envs/guardenv/bin/python")
CACHE = Path("/mnt/e/GRIP-CU/model_cache")
SOURCE = Path("/home/kieran/grip-cu-runs/fb_random9_control_20261105_seed2026")
OUT = Path(os.environ.get(
    "GRIP_FB_DIRECT_TIMING_OUT",
    "/home/kieran/grip-cu-runs/fb_phase1_followups_20261203/direct_full",
))
MODELS = [
    ("qwen_lambda0_seed2026", "qwen-7b", "/mnt/e/GRIP-CU/artifacts/sccl_review_followup_20261126/fb_generation_only/listed/adapter"),
    ("qwen_random9_seed2026", "qwen-7b", "/home/kieran/grip-cu-runs/fb_random9_control_20261105_seed2026/training/listed/adapter"),
    ("qwen_full_seed2026", "qwen-7b", "/home/kieran/grip-cu-runs/paper_retained/completion_20261104/fb15k237_2/adapter"),
    ("qwen_violation_only_seed2026", "qwen-7b", "/home/kieran/grip-cu-runs/fb_violation_only_control_20261106_seed2026/training/listed/adapter"),
    ("llama_lambda0_seed2026", "llama3-8b", "/mnt/e/GRIP-CU/artifacts/llama_four_20261111/fb15k237_2/b1/b1/adapter"),
    ("llama_full_seed2026", "llama3-8b", "/mnt/e/GRIP-CU/artifacts/llama_four_20261111/fb15k237_2/sccl/listed/adapter"),
]
TEST = SOURCE / "inputs/test.json"


def now() -> str:
    return datetime.now(timezone.utc).isoformat()


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def write(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    tmp.replace(path)


def main() -> int:
    OUT.mkdir(parents=True, exist_ok=True)
    env = dict(os.environ)
    exp_root = SCRIPT.parents[1]
    env.update({
        "PYTHONPYCACHEPREFIX": str(OUT / ".pycache"),
        "HF_HOME": str(OUT / ".cache/huggingface"),
        "TOKENIZERS_PARALLELISM": "false",
        "PYTHONPATH": os.pathsep.join([
            str(ROOT), str(ROOT / "13_base_method/grip-exp"), str(exp_root / "src"),
            str(exp_root / "scripts"), env.get("PYTHONPATH", ""),
        ]),
        "CUDA_VISIBLE_DEVICES": "0",
    })
    manifest = {
        "status": "running",
        "started_utc": now(),
        "python": str(PYTHON),
        "mode": "direct",
        "eval_file": str(TEST),
        "eval_sha256": sha256(TEST),
        "expected_count": 10000,
        "generation_batch_size": 2,
        "max_new_tokens": 32,
        "models": [],
    }
    write(OUT / "batch_status.json", manifest)
    for name, model, adapter in MODELS:
        run_dir = OUT / name
        run_dir.mkdir(parents=True, exist_ok=True)
        summary_path = run_dir / "summary.json"
        identity_path = run_dir / "identity.json"
        adapter_path = Path(adapter)
        adapter_hashes = {
            filename: sha256(adapter_path / filename)
            for filename in ("adapter_config.json", "adapter_model.safetensors")
        }
        if summary_path.is_file() and identity_path.is_file():
            summary = json.loads(summary_path.read_text(encoding="utf-8"))
            identity = json.loads(identity_path.read_text(encoding="utf-8"))
            if (
                summary.get("mode") == "direct"
                and summary.get("count") == 10000
                and identity.get("eval_file") == str(TEST)
                and identity.get("mode") == "direct"
                and identity.get("generation_batch_size") == 2
                and identity.get("adapter_sha256") == adapter_hashes
            ):
                manifest["models"].append({"name": name, "status": "already_complete", "summary": summary})
                write(OUT / "batch_status.json", manifest)
                continue

        argv = [
            str(PYTHON), str(SCRIPT), "--adapter-dir", adapter, "--model-name", model,
            "--model-cache-dir", str(CACHE), "--eval-file", str(TEST), "--output-dir", str(run_dir),
            "--mode", "direct", "--max-new-tokens", "32", "--progress-every", "100",
            "--generation-batch-size", "2",
        ]
        entry = {"name": name, "model": model, "adapter": adapter, "argv": argv, "started_utc": now(), "status": "running"}
        manifest["models"].append(entry)
        write(OUT / "batch_status.json", manifest)
        with (run_dir / "run.log").open("a", encoding="utf-8") as stream:
            stream.write(f"[{now()}] COMMAND {json.dumps(argv, ensure_ascii=False)}\n")
            stream.flush()
            result = subprocess.run(argv, cwd=ROOT, env=env, stdout=stream, stderr=subprocess.STDOUT)
            stream.write(f"[{now()}] EXIT_CODE {result.returncode}\n")
            stream.flush()
        entry["exit_code"] = result.returncode
        entry["completed_utc"] = now()
        entry["status"] = "completed" if result.returncode == 0 else "failed"
        if summary_path.is_file():
            entry["summary"] = json.loads(summary_path.read_text(encoding="utf-8"))
        write(OUT / "batch_status.json", manifest)
        if result.returncode:
            manifest.update(status="failed", failed_model=name, updated_utc=now())
            write(OUT / "batch_status.json", manifest)
            return result.returncode

    manifest.update(status="completed", completed_utc=now())
    write(OUT / "batch_status.json", manifest)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
