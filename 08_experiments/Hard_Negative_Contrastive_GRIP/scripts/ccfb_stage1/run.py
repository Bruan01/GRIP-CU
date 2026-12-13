"""Run the 16 missing seed-2026 test decodes from the experiment root."""

import fcntl
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time
import traceback
from datetime import datetime, timezone

ROOT = Path.cwd()
GRIP = ROOT.parent / "RecurrentGRIP/v1_1_nell23k_first_2026-08-29/grip-exp"
PYTHON = GRIP / ".venv/bin/python"
RUNS = ROOT / "results/runs"
RUN = RUNS / "ccfb_stage1_closed_set_seed2026"
CODE = Path(__file__).resolve().parent
CONFIG = CODE / "inputs.json"
PLAN = json.loads(CONFIG.read_text())


def sha256(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def verify(path, expected):
    if sha256(path) != expected:
        raise ValueError(f"SHA-256 mismatch: {path}")


def write_json(path, payload):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(payload, ensure_ascii=False, indent=2, allow_nan=False) + "\n")
    tmp.replace(path)


def status(state, **fields):
    event = dict(time=datetime.now(timezone.utc).isoformat(), state=state, **fields)
    write_json(RUN / "status.json", event)
    print(json.dumps(event), flush=True)


def key(model):
    return Path(model["backbone"].lower(), model["dataset"], model["arm"])


def environment():
    return dict(os.environ, CUDA_VISIBLE_DEVICES="0", HF_HUB_OFFLINE="1",
                TRANSFORMERS_OFFLINE="1", TOKENIZERS_PARALLELISM="false",
                PYTHONDONTWRITEBYTECODE="1",
                PYTHONPATH=os.pathsep.join(map(str, [GRIP, ROOT / "src", ROOT / "scripts"])))


def command(model, output):
    if model["backbone"] == "Llama":
        entry = [ROOT / "scripts/ccfb_llama_runtime.py", "test"]
        name = "llama3-8b"
    else:
        entry = [ROOT / "scripts/eval_listed_decode.py"]
        name = "qwen-7b"
    dataset = PLAN["datasets"][model["dataset"]]
    return list(map(str, [PYTHON, "-u", *entry,
                         "--adapter_dir", ROOT / model["adapter"], "--output_dir", output,
                         "--eval_file", ROOT / dataset["evaluation"], "--splits", "test",
                         "--model_name", name, "--model_cache_dir", GRIP / "model_cache",
                         "--decode", "closed_set", "--gen_max_length", "1000",
                         "--progress_every", "100"]))


def score(model):
    output = RUN / key(model)
    dataset = PLAN["datasets"][model["dataset"]]
    verify(ROOT / dataset["evaluation"], dataset["sha256"])
    verify(ROOT / model["greedy"], model["greedy_sha256"])
    adapter = ROOT / model["adapter"]
    verify(adapter / "adapter_model.safetensors", model["adapter_sha256"])
    output.mkdir(parents=True, exist_ok=True)
    cmd = command(model, output)
    identity = {"command": cmd, "manifest_sha256": sha256(CONFIG),
                "adapter_config_sha256": sha256(adapter / "adapter_config.json")}
    receipt = output / "inputs.json"
    predictions = output / "predictions_closed_set.jsonl"
    complete = output / "complete.json"
    if receipt.is_file():
        if json.loads(receipt.read_text()) != identity:
            raise ValueError(f"Changed inputs for {output}")
    elif predictions.exists() or complete.exists():
        raise ValueError(f"Unidentified existing output in {output}")
    else:
        write_json(receipt, identity)
    if complete.is_file():
        verify(predictions, json.loads(complete.read_text())["sha256"])
        return
    if shutil.disk_usage(output).free < 1024**3:
        raise RuntimeError("Less than one GiB free on the inference output filesystem")
    started = time.time()
    with (output / "scoring.log").open("a") as log:
        subprocess.run(cmd, cwd=GRIP, env=environment(), stdout=log,
                       stderr=subprocess.STDOUT, check=True)
    summary = json.loads((output / "summary_closed_set.json").read_text())
    if summary["all"]["count"] != dataset["test_rows"] or summary["candidate_invalid"]:
        raise ValueError(f"Unexpected count or prediction outside list: {output}")
    write_json(complete, {"sha256": sha256(predictions), "rows": dataset["test_rows"],
                          "last_attempt_seconds": time.time() - started})


def main():
    RUN.mkdir(parents=True, exist_ok=True)
    with (RUNS / "ccfb_gpu.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        jobs = [m for m in PLAN["models"] if "reuse_closed_set" not in m]
        for path, expected in PLAN["reference_code_sha256"].items():
            verify(ROOT / path, expected)
        failures = []
        for index, model in enumerate(jobs, 1):
            name = str(key(model))
            status("scoring", job=name, index=index, total=len(jobs), failures=failures)
            try:
                score(model)
            except (OSError, ValueError, RuntimeError, subprocess.CalledProcessError):
                traceback.print_exc()
                failures.append(name)
                continue
            status("scored", job=name, index=index, total=len(jobs))
        if failures:
            status("incomplete", failed_jobs=failures)
            return 1
        status("scoring_complete", jobs=len(jobs))
    status("analyzing")
    subprocess.run([PYTHON, "-B", CODE / "analyze.py"], check=True, env=environment())
    status("complete", jobs=len(jobs))
    return 0


if __name__ == "__main__":
    try:
        sys.exit(main())
    except BlockingIOError:
        sys.exit("The shared GPU lock is already held")
    except Exception as exc:
        status("failed", error=str(exc))
        raise
