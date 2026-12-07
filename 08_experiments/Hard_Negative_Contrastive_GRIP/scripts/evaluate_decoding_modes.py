#!/usr/bin/env python3
"""Resumable direct, trie-constrained, and 10-option rerank evaluation."""
from __future__ import annotations

import argparse
import json
import os
import statistics
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

HNG = Path(__file__).resolve().parents[1]
ROOT = HNG.parents[1]
BASELINE = ROOT / "13_base_method/grip-exp"
sys.path[:0] = [str(HNG / "scripts"), str(HNG / "src"), str(BASELINE)]

import torch
from train_listed_contrastive import exact_match, load_adapter, release_cuda
from hard_negative_grip.decode_io import eval_samples
from hard_negative_grip.official_lists import listed_relations_from_sample
from hard_negative_grip.task_file import load_graph_record, parse_model_answer
from grip.tasks.eval_tasks.grip_eval import GRIPEvalDataset
from grip.training.candidate_scorer import score_candidate_prompt


def build_option_trie(tokenizer, option_strings, prompt_len):
    """Compile exact <answer>option</answer> + EOS continuations into a trie."""
    trie = {}
    eos_id = tokenizer.eos_token_id
    if eos_id is None:
        raise ValueError("tokenizer has no EOS token; cannot close constrained output")
    options = list(dict.fromkeys(str(option) for option in option_strings))
    if not options:
        raise ValueError("the prompt contains no legal answer options")
    for option in options:
        target_text = f"<answer>{option}</answer>"
        ids = tokenizer.encode(target_text, add_special_tokens=False)
        if not ids or tokenizer.decode(ids, skip_special_tokens=False) != target_text:
            raise ValueError(f"tokenizer does not preserve target string exactly: {target_text!r}")
        node = trie
        for token_id in [*ids, eos_id]:
            node = node.setdefault(int(token_id), {})

    def prefix_allowed_tokens_fn(batch_id, input_ids):
        if batch_id != 0:
            raise ValueError("trie evaluation expects batch_size=1")
        generated = input_ids[int(prompt_len):].tolist()
        node = trie
        for token_id in generated:
            if token_id not in node:
                return [int(eos_id)]
            node = node[token_id]
        return list(node) if node else [int(eos_id)]

    return prefix_allowed_tokens_fn


def write_json(path: Path, value: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_name(path.name + ".tmp")
    temp.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    temp.replace(path)


def append_row(path: Path, row: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as stream:
        stream.write(json.dumps(row, ensure_ascii=False) + "\n")
        stream.flush()
        os.fsync(stream.fileno())


def read_rows(path: Path) -> list[dict]:
    rows = []
    if not path.exists():
        return rows
    with path.open(encoding="utf-8") as stream:
        for line in stream:
            try:
                rows.append(json.loads(line))
            except json.JSONDecodeError:
                break
    return rows


def summarize(rows: list[dict], *, mode: str, elapsed: float) -> dict:
    n = len(rows)
    times = [float(row["decode_seconds"]) for row in rows]
    return {
        "mode": mode,
        "count": n,
        "correct": sum(bool(row["correct"]) for row in rows),
        "em_percent": 100.0 * sum(bool(row["correct"]) for row in rows) / n if n else 0.0,
        "in_list_count": sum(bool(row["in_list"]) for row in rows),
        "in_list_percent": 100.0 * sum(bool(row["in_list"]) for row in rows) / n if n else 0.0,
        "mean_seconds_per_question": statistics.fmean(times) if times else 0.0,
        "median_seconds_per_question": statistics.median(times) if times else 0.0,
        "p95_seconds_per_question": sorted(times)[min(n - 1, int(0.95 * n))] if times else 0.0,
        "total_decode_seconds": sum(times),
        "wall_seconds_including_load_and_io": elapsed,
        "rerank_h1_percent": (
            100.0 * sum(bool(row["correct"]) for row in rows) / n
            if mode == "rerank" and n else None
        ),
        "rerank_mrr_percent": (
            100.0 * statistics.fmean(float(row["reciprocal_rank"]) for row in rows)
            if mode == "rerank" and n else None
        ),
        "rerank_h3_percent": (
            100.0 * sum(int(row["rank"]) <= 3 for row in rows) / n
            if mode == "rerank" and n else None
        ),
        "mean_gold_vs_best_negative_margin": (
            statistics.fmean(float(row["gold_margin"]) for row in rows)
            if mode == "rerank" and n else None
        ),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--adapter-dir", type=Path, required=True)
    parser.add_argument("--model-name", choices=("qwen-7b", "llama3-8b"), required=True)
    parser.add_argument("--model-cache-dir", type=Path, required=True)
    parser.add_argument("--eval-file", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--mode", choices=("direct", "trie", "rerank"), required=True)
    parser.add_argument("--limit", type=int, default=0, help="0 evaluates the full test set")
    parser.add_argument("--max-new-tokens", type=int, default=32)
    parser.add_argument("--generation-batch-size", type=int, default=1,
                        help="batch generations after left-padding prompts")
    parser.add_argument("--candidate-batch-size", type=int, default=2)
    parser.add_argument("--progress-every", type=int, default=100)
    parser.add_argument("--seed", type=int, default=2026)
    args = parser.parse_args()
    if (args.limit < 0 or args.candidate_batch_size < 1 or args.generation_batch_size < 1
            or args.progress_every < 1):
        raise ValueError("limit must be non-negative and candidate batch size positive")

    out = args.output_dir
    out.mkdir(parents=True, exist_ok=True)
    predictions = out / "predictions.jsonl"
    record = load_graph_record(args.eval_file)
    samples = eval_samples(record)
    if args.limit:
        samples = samples[:args.limit]
    options_by_id = {}
    for sample in samples:
        options = list(dict.fromkeys(listed_relations_from_sample(sample)))
        if len(options) != 10:
            raise ValueError(
                f"{sample['question_id']}: expected 10 prompt options, found {len(options)}"
            )
        targets = sample["answer"] if isinstance(sample["answer"], list) else [sample["answer"]]
        if not any(str(target) in options for target in targets):
            raise ValueError(f"{sample['question_id']}: gold answer is missing from its 10 options")
        options_by_id[str(sample["question_id"])] = options

    model_hash = {}
    for name in ("adapter_config.json", "adapter_model.safetensors"):
        path = args.adapter_dir / name
        if not path.is_file():
            raise FileNotFoundError(path)
        import hashlib
        digest = hashlib.sha256()
        with path.open("rb") as stream:
            for block in iter(lambda: stream.read(8 * 1024 * 1024), b""):
                digest.update(block)
        model_hash[name] = digest.hexdigest()
    identity = {
        "model_name": args.model_name,
        "adapter_dir": str(args.adapter_dir.resolve()),
        "adapter_sha256": model_hash,
        "eval_file": str(args.eval_file.resolve()),
        "mode": args.mode,
        "max_new_tokens": args.max_new_tokens,
        "generation_batch_size": args.generation_batch_size,
        "candidate_batch_size": args.candidate_batch_size,
        "seed": args.seed,
        "expected_count": len(samples),
    }
    identity_path = out / "identity.json"
    if identity_path.exists() and json.loads(identity_path.read_text()) != identity:
        raise ValueError("existing output identity differs; choose a new output directory")
    write_json(identity_path, identity)

    completed = {str(row["question_id"]): row for row in read_rows(predictions)}
    if len(completed) > len(samples) or not set(completed).issubset({str(x["question_id"]) for x in samples}):
        raise ValueError("existing predictions do not match this evaluation cohort")
    start = time.perf_counter()
    model = tokenizer = None
    try:
        namespace = argparse.Namespace(
            model_name=args.model_name, model_cache_dir=str(args.model_cache_dir), dtype="bfloat16"
        )
        model, tokenizer = load_adapter(namespace, args.adapter_dir, trainable=False)
        if not torch.cuda.is_available() or next(model.parameters()).device.type != "cuda":
            raise RuntimeError("GPU inference is required; CPU fallback would change timing")
        model.config.use_cache = True
        model.eval()
        if tokenizer.pad_token_id is None:
            if tokenizer.eos_token is None:
                raise ValueError("tokenizer needs a pad or EOS token for batched generation")
            tokenizer.pad_token = tokenizer.eos_token
        questions = [sample["question"] for sample in samples]
        answers = [sample["answer"] for sample in samples]
        dataset = GRIPEvalDataset(
            questions=questions,
            answers=answers,
            tokenizer=tokenizer,
            graph=record["graph"],
            title=record.get("title", "fb15k237_2"),
            no_graph_context=True,
        )
        torch.cuda.reset_peak_memory_stats()
        with torch.inference_mode():
            if args.mode in ("direct", "trie"):
                pending = [index for index, sample in enumerate(samples)
                           if str(sample["question_id"]) not in completed]
                original_padding_side = tokenizer.padding_side
                tokenizer.padding_side = "left"
                try:
                    for offset in range(0, len(pending), args.generation_batch_size):
                        indexes = pending[offset:offset + args.generation_batch_size]
                        batch_samples = [samples[index] for index in indexes]
                        batch_data = [dataset[index] for index in indexes]
                        prompt_rows = []
                        for input_ids, _question, _answer in batch_data:
                            ids = (input_ids.detach().cpu().reshape(-1).tolist()
                                   if hasattr(input_ids, "reshape") else list(input_ids))
                            prompt_rows.append({"input_ids": ids, "attention_mask": [1] * len(ids)})
                        padded = tokenizer.pad(prompt_rows, padding=True, return_tensors="pt")
                        input_ids = padded["input_ids"].to(next(model.parameters()).device)
                        attention_mask = padded["attention_mask"].to(input_ids.device)
                        prompt_len = input_ids.shape[-1]
                        kwargs = dict(
                            input_ids=input_ids,
                            attention_mask=attention_mask,
                            pad_token_id=(tokenizer.pad_token_id if tokenizer.pad_token_id is not None
                                          else tokenizer.eos_token_id),
                            eos_token_id=tokenizer.eos_token_id,
                            max_new_tokens=args.max_new_tokens,
                            do_sample=False,
                        )
                        if args.mode == "trie":
                            callbacks = [build_option_trie(
                                tokenizer,
                                options_by_id[str(sample["question_id"])],
                                prompt_len=prompt_len,
                            ) for sample in batch_samples]

                            def batch_prefix_allowed_tokens_fn(batch_id, generated_ids):
                                return callbacks[batch_id](0, generated_ids)

                            kwargs["prefix_allowed_tokens_fn"] = batch_prefix_allowed_tokens_fn
                        torch.cuda.synchronize()
                        tic = time.perf_counter()
                        generated = model.generate(**kwargs)
                        torch.cuda.synchronize()
                        batch_seconds = time.perf_counter() - tic
                        seconds_per_question = batch_seconds / len(indexes)
                        for row_index, (sample, batch_item) in enumerate(zip(batch_samples, batch_data)):
                            qid = str(sample["question_id"])
                            options = options_by_id[qid]
                            golds = sample["answer"] if isinstance(sample["answer"], list) else [sample["answer"]]
                            _tokens, question, _target = batch_item
                            continuation = generated[row_index, prompt_len:]
                            raw = tokenizer.decode(continuation, skip_special_tokens=True)
                            response = parse_model_answer(raw)
                            chosen = response
                            row = {
                                "question_id": qid,
                                "split": sample["split"],
                                "question": str(question[0]) if isinstance(question, (list, tuple)) else str(question),
                                "target": [str(item) for item in golds],
                                "candidate_relations": options,
                                "raw_response": raw.strip(),
                                "response": response,
                                "chosen_relation": chosen,
                                "correct": exact_match(chosen, [str(item) for item in golds]),
                                "in_list": chosen in options,
                                "decode_seconds": seconds_per_question,
                                "batch_wall_seconds": batch_seconds,
                                "generation_batch_size": len(indexes),
                                "mode": args.mode,
                                "gold_score": None,
                                "gold_margin": None,
                                "rank": None,
                                "reciprocal_rank": None,
                            }
                            append_row(predictions, row)
                            completed[qid] = row
                            if len(completed) <= 20:
                                print(json.dumps({
                                    "preview": len(completed), "question_id": qid,
                                    "target": row["target"], "response": row["response"],
                                    "in_list": row["in_list"], "seconds": round(seconds_per_question, 4),
                                    "batch_size": len(indexes),
                                }, ensure_ascii=False), flush=True)
                        done = len(completed)
                        if done == len(indexes) or done % args.progress_every < len(indexes) or done == len(samples):
                            write_json(out / "heartbeat.json", {
                                "status": "running", "completed": done, "expected": len(samples),
                                "em_so_far": sum(bool(item["correct"]) for item in completed.values()) / done,
                                "in_list_so_far": sum(bool(item["in_list"]) for item in completed.values()) / done,
                                "peak_allocated_gib": torch.cuda.max_memory_allocated() / 1024**3,
                                "peak_reserved_gib": torch.cuda.max_memory_reserved() / 1024**3,
                                "at": datetime.now(timezone.utc).isoformat(),
                            })
                            print(f"[{args.mode}] {done}/{len(samples)}", flush=True)
                finally:
                    tokenizer.padding_side = original_padding_side
            else:
                for index, sample in enumerate(samples):
                    qid = str(sample["question_id"])
                    if qid in completed:
                        continue
                    options = options_by_id[qid]
                    golds = sample["answer"] if isinstance(sample["answer"], list) else [sample["answer"]]
                    input_ids, question, answer = dataset[index]
                    input_ids = input_ids.to(next(model.parameters()).device)
                    torch.cuda.synchronize()
                    tic = time.perf_counter()
                    scored = score_candidate_prompt(
                        model,
                        tokenizer,
                        input_ids,
                        options,
                        score_clip=None,
                        candidate_batch_size=args.candidate_batch_size,
                    )
                    scores = [float(value) for value in scored.scores[0].detach().cpu().tolist()]
                    best = max(range(len(options)), key=lambda i: scores[i])
                    chosen = options[best]
                    raw = ""
                    response = chosen
                    gold_indexes = [i for i, option in enumerate(options) if str(option) in {str(x) for x in golds}]
                    gold_score = max(scores[i] for i in gold_indexes)
                    max_negative = max(score for i, score in enumerate(scores) if i not in gold_indexes)
                    gold_margin = gold_score - max_negative
                    gold_index = gold_indexes[0]
                    rank = 1 + sum(
                        score > gold_score or (score == gold_score and i < gold_index)
                        for i, score in enumerate(scores) if i != gold_index
                    )
                    torch.cuda.synchronize()
                    seconds = time.perf_counter() - tic
                    row = {
                        "question_id": qid,
                        "split": sample["split"],
                        "question": str(question[0]) if isinstance(question, (list, tuple)) else str(question),
                        "target": [str(item) for item in golds],
                        "candidate_relations": options,
                        "raw_response": raw.strip(),
                        "response": response,
                        "chosen_relation": chosen,
                        "correct": exact_match(chosen, [str(item) for item in golds]),
                        "in_list": chosen in options,
                        "decode_seconds": seconds,
                        "batch_wall_seconds": seconds,
                        "generation_batch_size": 1,
                        "mode": args.mode,
                        "gold_score": gold_score,
                        "gold_margin": gold_margin,
                        "rank": rank,
                        "reciprocal_rank": 1.0 / rank,
                    }
                    append_row(predictions, row)
                    completed[qid] = row
                    if len(completed) <= 20:
                        print(json.dumps({
                            "preview": len(completed), "question_id": qid,
                            "target": row["target"], "response": row["response"],
                            "in_list": row["in_list"], "seconds": round(seconds, 4),
                        }, ensure_ascii=False), flush=True)
                    done = len(completed)
                    if done == 1 or done % args.progress_every == 0 or done == len(samples):
                        write_json(out / "heartbeat.json", {
                            "status": "running", "completed": done, "expected": len(samples),
                            "em_so_far": sum(bool(item["correct"]) for item in completed.values()) / done,
                            "in_list_so_far": sum(bool(item["in_list"]) for item in completed.values()) / done,
                            "peak_allocated_gib": torch.cuda.max_memory_allocated() / 1024**3,
                            "peak_reserved_gib": torch.cuda.max_memory_reserved() / 1024**3,
                            "at": datetime.now(timezone.utc).isoformat(),
                        })
                        print(f"[{args.mode}] {done}/{len(samples)}", flush=True)
        ordered = [completed[str(sample["question_id"])] for sample in samples]
        if len(ordered) != len(samples):
            raise RuntimeError("evaluation ended with missing predictions")
        summary = summarize(ordered, mode=args.mode, elapsed=time.perf_counter() - start)
        summary.update(
            at=datetime.now(timezone.utc).isoformat(),
            adapter_sha256=model_hash,
            peak_allocated_gib=torch.cuda.max_memory_allocated() / 1024**3,
            peak_reserved_gib=torch.cuda.max_memory_reserved() / 1024**3,
            rerank_scored_continuations=10 * len(samples) if args.mode == "rerank" else 0,
            rerank_candidate_batch_size=args.candidate_batch_size if args.mode == "rerank" else None,
            generation_batch_size=args.generation_batch_size if args.mode != "rerank" else None,
        )
        write_json(out / "summary.json", summary)
        write_json(out / "heartbeat.json", {
            "status": "completed", "completed": len(samples), "expected": len(samples),
            "at": datetime.now(timezone.utc).isoformat(),
        })
        print(json.dumps(summary, ensure_ascii=False, indent=2), flush=True)
    finally:
        if model is not None:
            del model
        if tokenizer is not None:
            del tokenizer
        release_cuda()


if __name__ == "__main__":
    main()
