#!/usr/bin/env python3
"""Measure raw, paper-user-content, and actual GRIP evaluation prompt tokens."""

from __future__ import annotations

import ast
import csv
from datetime import datetime
import hashlib
import json
import os
from pathlib import Path
from typing import Iterable

# Tokenizer-only analysis: hide CUDA before importing Transformers.
os.environ["CUDA_VISIBLE_DEVICES"] = ""
os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")

from transformers import AutoTokenizer, __version__ as transformers_version  # noqa: E402


ROOT = Path(__file__).resolve().parents[2]
DATA_ROOT = ROOT / "04_benchmark" / "data"
OUTPUT_DIR = ROOT / "11_paper" / "artifacts" / "input_token_stats_20261201"
OUTPUT_JSON = OUTPUT_DIR / "input_token_stats.json"
OUTPUT_CSV = OUTPUT_DIR / "input_token_stats.csv"
QWEN_MODEL = Path("/mnt/e/GRIP-CU/model_cache/Qwen--Qwen2.5-7B-Instruct")
LLAMA_MODEL = Path("/mnt/e/GRIP-CU/model_cache/meta-llama--Llama-3.1-8B-Instruct")
DATASETS = {
    "NELL23K": DATA_ROOT / "nell23k" / "processed" / "processed_test.json",
    "CoDEx-M": DATA_ROOT / "codexm" / "processed" / "processed_test.json",
    "FB15K237-2": DATA_ROOT / "fb15k237_2" / "processed" / "processed_test.json",
    "WN18RR": DATA_ROOT / "wn18rr" / "processed" / "processed_test.json",
}
MODEL_SPECS = {
    "Qwen-7B": (QWEN_MODEL, "Qwen2.5-7B-Instruct"),
    "Llama-8B": (LLAMA_MODEL, "Llama-3.1-8B-Instruct"),
}
PUBLISHED_USER_CONTENT_TOKENS = {
    "Qwen-7B": {"NELL23K": 160.80, "CoDEx-M": 124.21, "FB15K237-2": 155.74},
    "Llama-8B": {"NELL23K": 160.33, "CoDEx-M": 124.61, "FB15K237-2": 152.75},
}
BATCH_SIZE = 256

BASE = ROOT / "13_base_method" / "grip-exp"
CONSTANTS_PY = BASE / "constants.py"
GRIP_EVAL_PY = BASE / "grip" / "tasks" / "eval_tasks" / "grip_eval.py"
BASE_EVAL_PY = BASE / "grip" / "tasks" / "eval_tasks" / "base.py"
STANDARD_EVAL_PY = BASE / "grip" / "tasks" / "eval_tasks" / "standard_eval.py"


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def assigned_string(path: Path, name: str, class_name: str | None = None) -> str:
    """Read a literal string assignment without importing the GRIP runtime."""
    tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
    body: Iterable[ast.stmt] = tree.body
    if class_name is not None:
        cls = next(
            node for node in tree.body
            if isinstance(node, ast.ClassDef) and node.name == class_name
        )
        body = cls.body
    for node in body:
        if isinstance(node, ast.Assign):
            if any(isinstance(target, ast.Name) and target.id == name for target in node.targets):
                value = ast.literal_eval(node.value)
                if isinstance(value, str):
                    return value
    raise KeyError(f"literal string assignment {class_name or '<module>'}.{name} not found in {path}")


def extract_prompts(path: Path) -> tuple[list[str], dict]:
    data = json.loads(path.read_text(encoding="utf-8"))
    if isinstance(data, dict):
        if not isinstance(data.get("questions"), list):
            for key in ("data", "items", "test"):
                if isinstance(data.get(key), list):
                    data = data[key]
                    break
        else:
            rows = data["questions"]
            prompts = []
            for index, row in enumerate(rows):
                # GRIP graph records store a question as [question_text, roots].
                if isinstance(row, list) and row and isinstance(row[0], str):
                    prompts.append(row[0])
                elif isinstance(row, str):
                    prompts.append(row)
                elif isinstance(row, dict):
                    for key in ("prompt", "question", "input", "query", "text"):
                        if isinstance(row.get(key), str):
                            prompts.append(row[key])
                            break
                    else:
                        raise KeyError(f"{path} row {index}: no text field in {list(row)}")
                else:
                    raise TypeError(f"{path} row {index}: unsupported question type {type(row).__name__}")
            return prompts, data

    prompts = []
    for index, row in enumerate(data):
        if isinstance(row, str):
            prompts.append(row)
        elif isinstance(row, list) and row and isinstance(row[0], str):
            prompts.append(row[0])
        elif isinstance(row, dict):
            for key in ("prompt", "question", "input", "query", "text"):
                if isinstance(row.get(key), str):
                    prompts.append(row[key])
                    break
            else:
                raise KeyError(f"{path} row {index}: no text field in {list(row)}")
        else:
            raise TypeError(f"{path} row {index}: unsupported question type {type(row).__name__}")
    return prompts, {}


def batch_token_lengths(tokenizer, texts: list[str], *, add_special_tokens: bool) -> list[int]:
    lengths: list[int] = []
    for start in range(0, len(texts), BATCH_SIZE):
        encoded = tokenizer(
            texts[start : start + BATCH_SIZE],
            add_special_tokens=add_special_tokens,
            padding=False,
            truncation=False,
            return_attention_mask=False,
        )
        lengths.extend(len(ids) for ids in encoded["input_ids"])
    return lengths


def render_chat_prompts(tokenizer, messages_for_prompt: list[list[dict]]) -> list[str]:
    return [
        tokenizer.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=True,
        )
        for messages in messages_for_prompt
    ]


def actual_grip_eval_lengths(tokenizer, rendered: list[str]) -> list[int]:
    """Mirror GRIPEvalDataset: tokenize its rendered chat with BOS guard."""
    lengths: list[int] = []
    bos = getattr(tokenizer, "bos_token", None)
    for start in range(0, len(rendered), BATCH_SIZE):
        batch = rendered[start : start + BATCH_SIZE]
        special_flags = {not (bos and text.startswith(bos)) for text in batch}
        if len(special_flags) != 1:
            raise ValueError("mixed GRIP BOS behavior in one batch; refusing an inexact count")
        encoded = tokenizer(
            batch,
            add_special_tokens=special_flags.pop(),
            padding=False,
            truncation=False,
            return_attention_mask=False,
        )
        lengths.extend(len(ids) for ids in encoded["input_ids"])
    return lengths


def average(values: list[int]) -> float:
    return round(sum(values) / len(values), 2) if values else 0.0


def token_ids_from_chat_result(result) -> list[int]:
    """Transformers 5.x returns BatchEncoding, so len(result) is not token count."""
    token_ids = result["input_ids"] if hasattr(result, "keys") and "input_ids" in result else result
    if hasattr(token_ids, "tolist"):
        token_ids = token_ids.tolist()
    if token_ids and isinstance(token_ids[0], list):
        if len(token_ids) != 1:
            raise ValueError("expected one chat conversation, received a batch")
        token_ids = token_ids[0]
    return list(token_ids)


def main() -> None:
    system_prompt = assigned_string(CONSTANTS_PY, "SYSTEM_PROMPT")
    answer_tag = assigned_string(CONSTANTS_PY, "ANSWER_TAG")
    grip_template = assigned_string(GRIP_EVAL_PY, "template", "GRIPEvalDataset")
    standard_template = assigned_string(STANDARD_EVAL_PY, "template", "StandardEvalDataset")
    answer_format = f"<{answer_tag}>[answer]</{answer_tag}>"

    output: dict = {
        "computed_at": datetime.now().astimezone().isoformat(timespec="seconds"),
        "environment": {
            "python": os.sys.version.split()[0],
            "transformers": transformers_version,
            "device": "CPU only; CUDA_VISIBLE_DEVICES is empty",
            "batch_size": BATCH_SIZE,
        },
        "tokenizers": {},
        "prompt_protocol": {
            "raw_question": "tokenizer.encode(question_text, add_special_tokens=True)",
            "chat_template_tokens": "provided snippet's user-only chat: apply_chat_template([user(question_text)], tokenize=True, add_generation_prompt=True)",
            "grip_standard_user_content": "StandardEvalDataset user string, counted with tokenizer.encode(user_content), matching run_llm.py's report_input_token_count operation; no graph context",
            "actual_sccl_generation_input": "GRIPEvalDataset with no_graph_context=True: official GRIP system prompt + actual title/question/answer-format user content, tokenizer chat template with add_generation_prompt=True, followed by the same BOS-guarded tokenizer call used at inference",
            "source_files": {
                str(path.relative_to(ROOT)): sha256(path)
                for path in (CONSTANTS_PY, GRIP_EVAL_PY, BASE_EVAL_PY, STANDARD_EVAL_PY)
            },
        },
        "published_reference_avg_input_tokens": {
            backbone: {
                **values,
                "WN18RR": None,
            }
            for backbone, values in PUBLISHED_USER_CONTENT_TOKENS.items()
        },
        "published_reference_source": "11_paper/main/tables/grip_published_baselines.tex; WN18RR has no row in the current table",
    }
    csv_rows = []

    for backbone, (model_path, model_id) in MODEL_SPECS.items():
        for required in ("tokenizer.json", "tokenizer_config.json"):
            if not (model_path / required).is_file():
                raise FileNotFoundError(f"missing local tokenizer file: {model_path / required}")
        tokenizer = AutoTokenizer.from_pretrained(
            str(model_path),
            trust_remote_code=True,
            local_files_only=True,
            use_fast=True,
        )
        output["tokenizers"][backbone] = {
            "model_id": model_id,
            "local_path": str(model_path),
            "tokenizer_config_sha256": sha256(model_path / "tokenizer_config.json"),
            "tokenizer_json_sha256": sha256(model_path / "tokenizer.json"),
            "bos_token": tokenizer.bos_token,
            "eos_token": tokenizer.eos_token,
            "datasets": {},
        }

        for dataset, data_path in DATASETS.items():
            prompts, record = extract_prompts(data_path)
            if not prompts:
                raise ValueError(f"no questions in {data_path}")
            title = str(record.get("title", dataset))
            data_hash = sha256(data_path)

            raw_lengths = batch_token_lengths(tokenizer, prompts, add_special_tokens=True)

            simple_chat_rendered = render_chat_prompts(
                tokenizer,
                [[{"role": "user", "content": prompt}] for prompt in prompts],
            )
            simple_chat_lengths = batch_token_lengths(
                tokenizer, simple_chat_rendered, add_special_tokens=False
            )
            # Confirm the batched form reproduces the snippet's direct tokenized template.
            check_n = min(8, len(prompts))
            for index in range(check_n):
                direct_ids = tokenizer.apply_chat_template(
                    [{"role": "user", "content": prompts[index]}],
                    tokenize=True,
                    add_generation_prompt=True,
                )
                if len(token_ids_from_chat_result(direct_ids)) != simple_chat_lengths[index]:
                    raise AssertionError(f"user-only chat token count mismatch: {backbone}/{dataset}/{index}")

            standard_user_contents = [
                standard_template.format(title=title, question=prompt)
                for prompt in prompts
            ]
            standard_lengths = batch_token_lengths(
                tokenizer, standard_user_contents, add_special_tokens=True
            )

            actual_user_contents = [
                grip_template.format(title=title, question=prompt) + answer_format
                for prompt in prompts
            ]
            actual_messages = [
                [
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": user_content},
                ]
                for user_content in actual_user_contents
            ]
            actual_rendered = render_chat_prompts(tokenizer, actual_messages)
            actual_lengths = actual_grip_eval_lengths(tokenizer, actual_rendered)

            # Compare against apply_chat_template(tokenize=True) for sample rows;
            # GRIPEvalDataset itself then uses the BOS-guarded tokenizer path above.
            for index in range(check_n):
                direct_ids = tokenizer.apply_chat_template(
                    actual_messages[index],
                    tokenize=True,
                    add_generation_prompt=True,
                )
                direct_len = len(token_ids_from_chat_result(direct_ids))
                if direct_len != actual_lengths[index]:
                    # Some tokenizer templates rely on tokenizer-added BOS. Record,
                    # rather than conceal, this expected path difference.
                    expected = actual_lengths[index]
                    bos = getattr(tokenizer, "bos_token", None)
                    starts_bos = bool(bos and actual_rendered[index].startswith(bos))
                    if starts_bos or expected - direct_len not in (0, 1):
                        raise AssertionError(f"actual prompt tokenization mismatch: {backbone}/{dataset}/{index}")

            entry = {
                "n": len(prompts),
                "input_sha256": data_hash,
                "avg_raw_tokens": average(raw_lengths),
                "avg_chat_template_tokens": average(simple_chat_lengths),
                "avg_grip_standard_user_content_tokens": average(standard_lengths),
                "avg_actual_sccl_inference_input_tokens": average(actual_lengths),
                "actual_prompt_counts_include_system_prompt": True,
                "actual_prompt_counts_include_answer_format": True,
                "actual_prompt_counts_include_generation_prefix": True,
                "actual_prompt_title": title,
            }
            reference = PUBLISHED_USER_CONTENT_TOKENS[backbone].get(dataset)
            entry["paper_reference_user_content_tokens"] = reference
            entry["delta_user_content_vs_paper_tokens"] = (
                round(entry["avg_grip_standard_user_content_tokens"] - reference, 2)
                if reference is not None
                else None
            )
            output["tokenizers"][backbone]["datasets"][dataset] = entry
            csv_rows.append({"backbone": backbone, "dataset": dataset, **entry})
            print(backbone, dataset, json.dumps(entry, ensure_ascii=False))

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    OUTPUT_JSON.write_text(json.dumps(output, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    fields = list(csv_rows[0])
    with OUTPUT_CSV.open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(csv_rows)
    print("WROTE", OUTPUT_JSON)
    print("WROTE", OUTPUT_CSV)


if __name__ == "__main__":
    main()
