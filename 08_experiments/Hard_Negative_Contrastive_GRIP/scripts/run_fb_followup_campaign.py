#!/home/kieran/miniconda3/envs/guardenv/bin/python
"""Resume the remaining FB15K237-2 inference and training follow-up campaign."""

from __future__ import annotations

import json
import os
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path


SCRIPT = Path(__file__).resolve()
HNG = SCRIPT.parents[1]
ROOT = HNG.parents[1]
PYTHON = Path("/home/kieran/miniconda3/envs/guardenv/bin/python")
FOLLOWUP = Path("/home/kieran/grip-cu-runs/fb_phase1_followups_20261203")
PHASE0_STATUS = FOLLOWUP / "phase0_remaining_status.json"
STATUS_PATH = FOLLOWUP / "remaining_campaign_status.json"
LOG_DIR = FOLLOWUP / "campaign_logs"
DIRECT_SWEEP = SCRIPT.with_name("run_fb_direct_timing_sweep.py")
BANK_BUILDER = SCRIPT.with_name("prepare_fb_followup_banks.py")
TRAIN_DRIVER = SCRIPT.with_name("run_fb_phase1_followup.py")
THRESHOLD_EM = 88.5


def now() -> str:
    return datetime.now(timezone.utc).isoformat()


def read_json(path: Path, default=None):
    if not path.is_file():
        return default
    return json.loads(path.read_text(encoding="utf-8"))


def write_json(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_name(path.name + ".tmp")
    temp.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    temp.replace(path)


def completed_training_run(name: str, *, require_rerank: bool = False) -> dict | None:
    result = read_json(FOLLOWUP / name / "result.json")
    if not isinstance(result, dict) or result.get("status") != "completed":
        return None
    direct = result.get("direct")
    if not isinstance(direct, dict) or direct.get("count") != 10000:
        return None
    if require_rerank and not isinstance(result.get("rerank"), dict):
        return None
    return result


def run_command(stage: str, command: list[str], env: dict[str, str], *, cwd: Path = ROOT) -> int:
    LOG_DIR.mkdir(parents=True, exist_ok=True)
    log_path = LOG_DIR / f"{stage}.log"
    with log_path.open("a", encoding="utf-8") as stream:
        stream.write(f"\n[{now()}] COMMAND {json.dumps(command, ensure_ascii=False)}\n")
        stream.flush()
        result = subprocess.run(command, cwd=cwd, env=env, stdout=stream, stderr=subprocess.STDOUT)
        stream.write(f"\n[{now()}] EXIT_CODE {result.returncode}\n")
        stream.flush()
    return result.returncode


def wait_for_phase0(state: dict) -> None:
    while True:
        prior = read_json(PHASE0_STATUS)
        if not isinstance(prior, dict):
            raise RuntimeError(f"missing Phase 0 status file: {PHASE0_STATUS}")
        if prior.get("status") == "completed":
            state["phase0"] = {"status": "completed", "source_status": str(PHASE0_STATUS), "checked_at_utc": now()}
            write_json(STATUS_PATH, state)
            return
        if prior.get("status") == "failed":
            raise RuntimeError(f"Phase 0 queue failed: {prior.get('failed_run')}")
        state["phase0"] = {"status": "waiting", "source_status": str(PHASE0_STATUS), "checked_at_utc": now()}
        write_json(STATUS_PATH, state)
        time.sleep(30)


def run_direct_sweep(state: dict, env: dict[str, str]) -> None:
    status = read_json(FOLLOWUP / "direct_full/batch_status.json", {})
    if status.get("status") == "completed":
        state["direct_full"] = {"status": "completed", "source_status": str(FOLLOWUP / "direct_full/batch_status.json")}
        write_json(STATUS_PATH, state)
        return
    state["direct_full"] = {"status": "running", "started_at_utc": now(), "command": [str(PYTHON), str(DIRECT_SWEEP)]}
    write_json(STATUS_PATH, state)
    code = run_command("direct_full", [str(PYTHON), str(DIRECT_SWEEP)], env)
    if code != 0:
        state["direct_full"].update(status="failed", exit_code=code, failed_at_utc=now())
        write_json(STATUS_PATH, state)
        raise subprocess.CalledProcessError(code, [str(PYTHON), str(DIRECT_SWEEP)])
    batch = read_json(FOLLOWUP / "direct_full/batch_status.json", {})
    if batch.get("status") != "completed":
        state["direct_full"].update(status="failed", error="sweep exited without a completed batch status", failed_at_utc=now())
        write_json(STATUS_PATH, state)
        raise RuntimeError("Direct timing sweep exited without a completed batch status")
    state["direct_full"].update(status="completed", completed_at_utc=now())
    write_json(STATUS_PATH, state)


def build_tfcl_bank(seed: int, env: dict[str, str], state: dict) -> None:
    bank_dir = FOLLOWUP / f"tf_cl_seed{seed}"
    metadata = read_json(bank_dir / "metadata.json", {})
    parameters = metadata.get("parameters", {})
    if (
        (bank_dir / "tf_cl_k9.jsonl").is_file()
        and parameters.get("seed") == seed
        and metadata.get("rows_written") == 3109
    ):
        return
    command = [str(PYTHON), str(BANK_BUILDER), "tf-cl", "--output-dir", str(bank_dir), "--seed", str(seed), "--tau-f", "1.0"]
    key = f"tfcl_bank_seed{seed}"
    state[key] = {"status": "running", "started_at_utc": now(), "command": command}
    write_json(STATUS_PATH, state)
    code = run_command(key, command, env)
    metadata = read_json(bank_dir / "metadata.json", {})
    parameters = metadata.get("parameters", {})
    if code != 0 or parameters.get("seed") != seed or metadata.get("rows_written") != 3109:
        state[key].update(status="failed", exit_code=code, failed_at_utc=now(), metadata=metadata)
        write_json(STATUS_PATH, state)
        if code:
            raise subprocess.CalledProcessError(code, command)
        raise RuntimeError(f"TF-CL bank did not meet the expected 3,109-row contract for seed {seed}")
    state[key].update(status="completed", completed_at_utc=now(), metadata=metadata)
    write_json(STATUS_PATH, state)


def train_case(case: str, seed: int, *, rerank: bool, env: dict[str, str], state: dict) -> dict:
    name = f"{case}_seed{seed}" if case != "coarse_m30" else "coarse_m30_seed2026"
    existing = completed_training_run(name, require_rerank=rerank)
    key = f"training_{name}"
    if existing is not None:
        state[key] = {"status": "completed", "result_path": str(FOLLOWUP / name / "result.json"),
                      "direct_em_percent": existing["direct"].get("em_percent"),
                      "rerank_h1_percent": (existing.get("rerank") or {}).get("rerank_h1_percent")}
        write_json(STATUS_PATH, state)
        return existing

    command = [str(PYTHON), str(TRAIN_DRIVER), case, "--seed", str(seed)]
    if rerank:
        command.append("--evaluate-rerank")
    state[key] = {"status": "running", "started_at_utc": now(), "command": command}
    write_json(STATUS_PATH, state)
    code = run_command(key, command, env)
    result = completed_training_run(name, require_rerank=rerank)
    if code != 0 or result is None:
        state[key].update(status="failed", exit_code=code, failed_at_utc=now())
        write_json(STATUS_PATH, state)
        if code:
            raise subprocess.CalledProcessError(code, command)
        raise RuntimeError(f"training job {name} did not produce a verified 10,000-row result")
    state[key].update(status="completed", completed_at_utc=now(),
                      direct_em_percent=result["direct"].get("em_percent"),
                      rerank_h1_percent=(result.get("rerank") or {}).get("rerank_h1_percent"))
    write_json(STATUS_PATH, state)
    return result


def main() -> int:
    if Path(sys.executable).resolve() != PYTHON.resolve():
        raise SystemExit(f"Use the registered Python: {PYTHON}")
    FOLLOWUP.mkdir(parents=True, exist_ok=True)
    env = dict(os.environ)
    exp_root = SCRIPT.parents[1]
    env.update({
        "PYTHONPYCACHEPREFIX": str(FOLLOWUP / ".pycache"),
        "HF_HOME": str(FOLLOWUP / ".cache/huggingface"),
        "TOKENIZERS_PARALLELISM": "false",
        "PYTHONPATH": os.pathsep.join([
            str(ROOT), str(ROOT / "13_base_method/grip-exp"), str(exp_root / "src"),
            str(exp_root / "scripts"), env.get("PYTHONPATH", ""),
        ]),
        "CUDA_VISIBLE_DEVICES": "0",
    })
    state = read_json(STATUS_PATH, {"status": "running", "started_at_utc": now(), "stages": []})
    state.update(status="running", resumed_at_utc=now(), runner=str(SCRIPT))
    write_json(STATUS_PATH, state)
    try:
        wait_for_phase0(state)
        run_direct_sweep(state, env)

        # Run TF-CL first; only expand to seeds 2027/2028 at the user's 88.5% gate.
        build_tfcl_bank(2026, env, state)
        tfcl_2026 = train_case("tf_cl", 2026, rerank=False, env=env, state=state)
        tfcl_em = float(tfcl_2026["direct"]["em_percent"])
        if tfcl_em >= THRESHOLD_EM:
            state["tfcl_seed_gate"] = {"status": "passed", "threshold_em_percent": THRESHOLD_EM,
                                       "observed_em_percent": tfcl_em, "additional_seeds": [2027, 2028]}
            write_json(STATUS_PATH, state)
            for seed in (2027, 2028):
                build_tfcl_bank(seed, env, state)
                train_case("tf_cl", seed, rerank=False, env=env, state=state)
        else:
            state["tfcl_seed_gate"] = {"status": "not_met", "threshold_em_percent": THRESHOLD_EM,
                                       "observed_em_percent": tfcl_em, "additional_seeds": []}
            write_json(STATUS_PATH, state)

        train_case("simpo_listwise", 2026, rerank=False, env=env, state=state)
        train_case("hard_pairwise_simpo", 2026, rerank=False, env=env, state=state)
        train_case("coarse_m30", 2026, rerank=True, env=env, state=state)
        state.update(status="completed", completed_at_utc=now())
        write_json(STATUS_PATH, state)
        return 0
    except BaseException as exc:
        state.update(status="failed", error=repr(exc), failed_at_utc=now())
        write_json(STATUS_PATH, state)
        raise


if __name__ == "__main__":
    raise SystemExit(main())
