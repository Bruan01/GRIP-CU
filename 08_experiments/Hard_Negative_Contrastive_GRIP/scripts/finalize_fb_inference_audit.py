#!/usr/bin/env python3
"""Wait for the FB inference queue, validate, write back, and close the milestone."""
from __future__ import annotations

import argparse
import csv
import fcntl
import hashlib
import json
import os
from datetime import datetime
from pathlib import Path
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[3]
PYTHON = Path("/home/kieran/miniconda3/envs/guardenv/bin/python")
RUN_ROOT = Path("/home/kieran/grip-cu-runs/fb_inference_audit_20261207")
ARTIFACT_DIR = ROOT / "11_paper/artifacts/fb_inference_audit_20261207"
MANIFEST = RUN_ROOT / "finalizer_baseline_manifest.json"
SUMMARIZER = ROOT / "08_experiments/Hard_Negative_Contrastive_GRIP/scripts/summarize_fb_inference_audit.py"
CLOSEOUT = ROOT / ".codex/hooks/task_closeout.py"
EXPECTED_JOBS = 25

TRACKED_PATHS = [
    "08_experiments/Hard_Negative_Contrastive_GRIP/scripts/audit_llama_trie_disagreements.py",
    "08_experiments/Hard_Negative_Contrastive_GRIP/scripts/run_fb_inference_audit.py",
    "08_experiments/Hard_Negative_Contrastive_GRIP/scripts/summarize_fb_inference_audit.py",
    "08_experiments/Hard_Negative_Contrastive_GRIP/scripts/finalize_fb_inference_audit.py",
    "11_paper/artifacts/fb_inference_audit_20261207/PLAN.md",
    "11_paper/artifacts/fb_inference_audit_20261207/direct_seed_baseline.json",
    "11_paper/artifacts/fb_inference_audit_20261207/llama_full_trie_rerank_error_sample.json",
    "11_paper/artifacts/fb_inference_audit_20261207/m30_sampler_scope_audit.json",
    "11_paper/artifacts/fb_inference_audit_20261207/reused_prior_evaluations.json",
    "11_paper/artifacts/fb_inference_audit_20261207/phase1_inference_metrics.csv",
    "11_paper/artifacts/fb_inference_audit_20261207/multiseed_inference_metrics.csv",
    "11_paper/artifacts/fb_inference_audit_20261207/multiseed_inference_stats.json",
    "11_paper/artifacts/fb_inference_audit_20261207/RESULTS.md",
    "11_paper/artifacts/fb_inference_audit_20261207/COMPLETION.json",
    "11_paper/paper_experiment_matrix.md",
    "11_paper/results_status.md",
    "11_paper/artifacts/evidence_ledger.md",
]


def read_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def atomic_write(path: Path, content: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_name(path.name + ".tmp")
    temp.write_text(content, encoding="utf-8")
    temp.replace(path)


def git(*args: str) -> str:
    return subprocess.run(
        ["git", *args], cwd=ROOT, check=True, capture_output=True, text=True
    ).stdout.strip()


def verify_baseline() -> None:
    data = read_json(MANIFEST)
    for relative, expected in data["sha256"].items():
        path = ROOT / relative
        if not path.is_file() or sha256(path) != expected:
            raise RuntimeError(
                f"selected project file changed after the finalizer was armed: {relative}; "
                "stopping before paper writeback/commit"
            )
    if git("branch", "--show-current") != data["branch"]:
        raise RuntimeError("current branch changed after the finalizer was armed; refusing closeout")


def await_campaign() -> dict:
    status_path = RUN_ROOT / "campaign_status.json"
    while True:
        if not status_path.is_file():
            time.sleep(60)
            continue
        status = read_json(status_path)
        failed = [job["job_id"] for job in status.get("jobs", []) if job.get("status") == "failed"]
        if failed:
            raise RuntimeError(f"inference campaign has failed jobs: {failed}")
        if (
            status.get("status") == "completed"
            and int(status.get("completed_jobs", -1)) == EXPECTED_JOBS
            and len(status.get("jobs", [])) == EXPECTED_JOBS
            and all(job.get("status") == "completed" for job in status["jobs"])
        ):
            return status
        time.sleep(60)


def phase1_rows() -> list[dict]:
    with (ARTIFACT_DIR / "phase1_inference_metrics.csv").open(newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def result_highlights() -> tuple[str, str, str]:
    rows = phase1_rows()
    stats = read_json(ARTIFACT_DIR / "multiseed_inference_stats.json")
    lines = []
    for row in rows:
        lines.append(
            f"{row['method']} Direct/Trie/H@1/MRR/H@3="
            f"{float(row['direct_em_percent']):.2f}/{float(row['trie_em_percent']):.2f}/"
            f"{float(row['rerank_h1_percent']):.2f}/{float(row['rerank_mrr_percent']):.2f}/"
            f"{float(row['rerank_h3_percent']):.2f}%"
        )
    arm_metrics = stats["seed_level_summary_mean_sd"]
    arm_lines = []
    for arm in ("full", "random9", "generation_only"):
        vals = arm_metrics[arm]
        fmt = lambda key: f"{vals[key]['mean']:.2f}±{vals[key]['sd_sample']:.2f}"
        arm_lines.append(
            f"{arm}: Direct {fmt('direct_em_percent')}, Trie {fmt('trie_em_percent')}, "
            f"Rerank H@1 {fmt('rerank_h1_percent')}, MRR {fmt('rerank_mrr_percent')}"
        )
    tests = stats["paired_seed_level_t_tests"]
    p_bits = []
    for control in ("random9", "generation_only"):
        for metric in ("trie_em_percent", "rerank_h1_percent", "rerank_mrr_percent"):
            item = tests[control][metric]
            p_bits.append(
                f"Full−{control} {metric}: mean {item['mean_difference_pp']:+.2f} pp, "
                f"paired-t p={item['p_value']:.4f}, exact-sign p={item['exact_paired_sign_test_p']:.4f}"
            )
    return "\n".join(lines), "\n".join(arm_lines), "\n".join(p_bits)


def write_paper_updates(status: dict) -> None:
    phase_text, seed_text, test_text = result_highlights()
    result_ref = "`artifacts/fb_inference_audit_20261207/RESULTS.md`"
    caveat = "三次训练种子是跨运行统计单位（n=3）；不能将每种子10,000道题当成独立训练重复。"

    matrix_path = ROOT / "11_paper/paper_experiment_matrix.md"
    matrix = matrix_path.read_text(encoding="utf-8")
    start = "2026-12-07推理后续核查进行中："
    replacement = (
        "2026-12-08推理后续核查完成：Llama Full 的20条错例抽检与200次tokenizer续接检查为0边界错位；"
        "M=30 的ρ=1/3均匀底项覆盖完整P_q，仅读取Top-30违例分数（93,270/724,397，减少87.12%）。"
        f"Phase 1 指标：{'; '.join(phase_text.splitlines())}。三臂九 adapter 的 Direct/Trie/Rerank 均值±SD："
        f"{'; '.join(seed_text.splitlines())}。{caveat}完整指标及配对检验见{result_ref}。"
    )
    matrix_lines = matrix.splitlines()
    pending_index = next((i for i, line in enumerate(matrix_lines) if line.startswith(start)), None)
    if pending_index is None:
        if not any(line.startswith("2026-12-08推理后续核查完成：") for line in matrix_lines):
            raise RuntimeError("paper experiment matrix progress marker is missing")
    else:
        matrix_lines[pending_index] = replacement
        atomic_write(matrix_path, "\n".join(matrix_lines) + "\n")

    ledger_path = ROOT / "11_paper/artifacts/evidence_ledger.md"
    ledger = ledger_path.read_text(encoding="utf-8")
    old_prefix = "2026-12-07 推理后续审计（部分完成，性能队列进行中）："
    ledger_replacement = (
        "2026-12-08 推理后续审计完成：Llama Full 的20条‘Rerank正确/Trie错误’样本来自2,018条分歧的等距分位点；"
        "200个候选续接全部通过目标往返、prompt前缀稳定与Trie continuation一致性，0个tokenizer边界错位。"
        "这支持受约束逐token贪心与全序列长度归一化重排存在目标差异，不证明首个分歧token是唯一机制。"
        "M=30审计覆盖3,109题，ρ=1/3底项覆盖完整P_q（227–232关系），只读取Top-30的93,270个违例分数，"
        "较724,397全池读取减少87.12%。Phase 1 与九 adapter 指标、三种子均值/方差及配对检验已验证，"
        f"详见 {result_ref} 与配套CSV/JSON；{caveat}"
    )
    ledger_lines = ledger.splitlines()
    pending_index = next((i for i, line in enumerate(ledger_lines) if line.startswith(old_prefix)), None)
    if pending_index is None:
        if not any(line.startswith("2026-12-08 推理后续审计完成：") for line in ledger_lines):
            raise RuntimeError("evidence ledger progress marker is missing")
    else:
        ledger_lines[pending_index] = ledger_replacement
        atomic_write(ledger_path, "\n".join(ledger_lines) + "\n")

    results_path = ROOT / "11_paper/results_status.md"
    results = results_path.read_text(encoding="utf-8")
    heading = "## 2026-12-08 推理后续核查完成\n"
    if heading not in results:
        insert = (
            heading
            + "\n"
            + f"{caveat} Phase 1 Direct EM、Trie EM/in-list、Rerank H@1/MRR/H@3、margin 与秒/题，"
            + "以及 Full/Random-9/Generation-only 三种子九 adapter 指标均已完成同一10,000题测试集核验。\n\n"
            + "**Phase 1 指标：**\n\n"
            + "\n".join(f"- {line}" for line in phase_text.splitlines())
            + "\n\n**三臂种子均值 ± 样本标准差：**\n\n"
            + "\n".join(f"- {line}" for line in seed_text.splitlines())
            + "\n\n**训练种子配对检验：**\n\n"
            + "\n".join(f"- {line}" for line in test_text.splitlines())
            + f"\n\n详细逐种子表、耗时和统计限制见 {result_ref}。"
            + " Llama/M=30 审计明细见同目录 JSON；本次未启动 Phase 2 训练。\n\n"
        )
        results = results.replace("# Results status：必须保留在论文工作区\n", "# Results status：必须保留在论文工作区\n\n" + insert, 1)
        atomic_write(results_path, results)

    plan_path = ARTIFACT_DIR / "PLAN.md"
    plan = plan_path.read_text(encoding="utf-8")
    if "## 最终完成记录（2026-12-08）" not in plan:
        plan += (
            "\n## 最终完成记录（2026-12-08）\n\n"
            f"- Campaign status：{status['completed_jobs']}/{EXPECTED_JOBS} jobs completed；"
            "25组逐题结果全部通过 cohort、候选清单、qid唯一性和in-list核验。\n"
            f"- 指标、均值/SD、训练种子配对检验及审计边界见 {result_ref}、"
            "`multiseed_inference_stats.json` 和论文矩阵；三种子推断以训练运行作单位。\n"
            "- 全程未启动Phase 2训练；直接EM与受约束Trie、序列重排是不同推理口径，分别报告。\n"
        )
        atomic_write(plan_path, plan)


def invoke_closeout() -> dict:
    title = "FB15K237-2推理核查与三种子评测"
    summary = (
        "完成Llama Full Trie/Rerank错例与tokenizer边界审计、M=30均匀底项覆盖审计，"
        "补齐TF-CL/SimPO/Hard-pairwise/M=30推理指标，并完成Full、Random-9、Generation-only三臂"
        "2026/2027/2028九个adapter的Trie和Rerank指标。三种子均值、SD及训练运行层配对检验"
        "已写回论文矩阵与结果状态。"
    )
    validation = (
        "guardenv汇总器验证25/25评测任务、每任务10,000题、共同qid顺序/gold/candidate cohort、"
        "唯一qid及in-list=100%；Llama tokenizer抽检200次续接为0边界错位；M=30审计3,109题，"
        "确认ρ=1/3覆盖完整P_q，GRIP分数读取减少87.12%。三种子统计以训练run为单位，n=3，"
        "不把30,000条query当独立训练重复。"
    )
    lesson = (
        "复用旧推理结果前需核对adapter哈希、测试cohort、候选顺序和打分规则；"
        "Trie与全序列重排回答不同推理目标，tokenizer续接抽检可排除边界拼接错误，"
        "但抽样错例只支持机制解释，不能单独证明因果。"
    )
    paths = [*TRACKED_PATHS,
             "11_paper/paper_experiment_matrix.md",
             "11_paper/results_status.md",
             "11_paper/artifacts/evidence_ledger.md"]
    proc = subprocess.run(
        [str(PYTHON), str(CLOSEOUT), "finish", "--cwd", str(ROOT), "--title", title,
         "--summary", summary, "--validation", validation, "--lesson", lesson,
         "--milestone", "--paths", *paths],
        cwd=ROOT, capture_output=True, text=True,
    )
    if proc.returncode != 0:
        raise RuntimeError(f"task closeout failed ({proc.returncode}): {proc.stderr or proc.stdout}")
    return json.loads(proc.stdout)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--preflight-only", action="store_true")
    args = parser.parse_args()
    RUN_ROOT.mkdir(parents=True, exist_ok=True)
    lock = (RUN_ROOT / ".finalizer.lock").open("a+")
    try:
        fcntl.flock(lock.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        print(json.dumps({"status": "another-finalizer-active"}), flush=True)
        return 0

    if args.preflight_only:
        print(json.dumps({
            "status": "preflight_pass",
            "python_exists": PYTHON.is_file(),
            "summarizer_exists": SUMMARIZER.is_file(),
            "closeout_exists": CLOSEOUT.is_file(),
            "expected_jobs": EXPECTED_JOBS,
            "branch": git("branch", "--show-current"),
            "manifest_exists": MANIFEST.is_file(),
        }, ensure_ascii=False, indent=2))
        return 0

    baseline = read_json(MANIFEST)
    if git("branch", "--show-current") != baseline["branch"]:
        raise RuntimeError("branch changed after the finalizer was armed; refusing closeout")
    status = await_campaign()
    verify_baseline()

    env = os.environ.copy()
    extra = [str(ROOT / "13_base_method/grip-exp"),
             str(ROOT / "08_experiments/Hard_Negative_Contrastive_GRIP/src"), str(ROOT)]
    if env.get("PYTHONPATH"):
        extra.append(env["PYTHONPATH"])
    env["PYTHONPATH"] = os.pathsep.join(extra)
    env["PYTHONUNBUFFERED"] = "1"
    subprocess.run(
        [str(PYTHON), str(SUMMARIZER), "--run-root", str(RUN_ROOT),
         "--output-dir", str(ARTIFACT_DIR)], cwd=ROOT, env=env, check=True,
    )
    verify_baseline()
    write_paper_updates(status)

    completion = {
        "schema": "fb-inference-audit-completion-v1",
        "status": "validated_and_written_back",
        "completed_at_local": datetime.now().astimezone().isoformat(timespec="seconds"),
        "branch": baseline["branch"],
        "campaign_jobs_completed": status["completed_jobs"],
        "campaign_jobs_expected": EXPECTED_JOBS,
        "results_md_sha256": sha256(ARTIFACT_DIR / "RESULTS.md"),
        "phase1_csv_sha256": sha256(ARTIFACT_DIR / "phase1_inference_metrics.csv"),
        "multiseed_csv_sha256": sha256(ARTIFACT_DIR / "multiseed_inference_metrics.csv"),
        "statistics_sha256": sha256(ARTIFACT_DIR / "multiseed_inference_stats.json"),
        "phase2_training_started": False,
    }
    atomic_write(ARTIFACT_DIR / "COMPLETION.json", json.dumps(completion, ensure_ascii=False, indent=2) + "\n")

    receipt = invoke_closeout()
    completion.update({
        "status": "milestone_closed",
        "commit": receipt["commit"],
        "branch": receipt["branch"],
        "task_summary": receipt["note"],
        "paths_committed": receipt["paths"],
    })
    # The closeout has already committed the pre-closeout completion record. Store
    # the receipt outside the repository to avoid creating a second unplanned commit.
    out = RUN_ROOT / "finalizer_receipt.json"
    atomic_write(out, json.dumps(completion, ensure_ascii=False, indent=2) + "\n")
    print(json.dumps(completion, ensure_ascii=False, indent=2), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
