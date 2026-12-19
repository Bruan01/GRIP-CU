#!/home/kieran/miniconda3/envs/guardenv/bin/python
"""Audit and compare Direct, trie-constrained, and 10-option rerank results."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
from pathlib import Path


FOLLOWUP = Path("/home/kieran/grip-cu-runs/fb_phase1_followups_20261203")
DEFAULT_OUT = Path("11_paper/artifacts/fb_decoding_modes_seed2026")


def read_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def cohort_hash(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open(encoding="utf-8") as stream:
        for line in stream:
            row = json.loads(line)
            payload = json.dumps(
                [row.get("question_id"), row.get("question"), row.get("target")],
                ensure_ascii=False,
                separators=(",", ":"),
            ).encode("utf-8")
            digest.update(payload + b"\n")
    return digest.hexdigest()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUT)
    args = parser.parse_args()
    source = read_json(FOLLOWUP / "baseline_mode_sources.json")
    if source.get("status") != "pass" or source.get("cohort_count") != 10000:
        raise ValueError("baseline source audit did not pass its 10,000-row contract")

    rows = []
    shared_cohort = None
    for item in source["models"]:
        name = item["name"]
        direct_dir = FOLLOWUP / "direct_full" / name
        trie_dir = FOLLOWUP / "trie_full" / name
        direct = read_json(direct_dir / "summary.json")
        trie = read_json(trie_dir / "summary.json")
        direct_identity = read_json(direct_dir / "identity.json")
        trie_identity = read_json(trie_dir / "identity.json")
        rerank = read_json(Path(item["rerank_summary"]))
        rerank_identity = read_json(Path(item["rerank_identity"]))

        if direct.get("count") != 10000 or trie.get("count") != 10000 or item.get("rerank_count") != 10000:
            raise ValueError(f"incomplete 10,000-question result for {name}")
        if direct.get("mode") != "direct" or trie.get("mode") != "trie":
            raise ValueError(f"unexpected decoding modes for {name}")
        if trie.get("in_list_percent") != 100.0:
            raise ValueError(f"trie constraint violated candidate membership for {name}")
        adapter_hashes = item["adapter_sha256"]
        if direct.get("adapter_sha256") != adapter_hashes or trie.get("adapter_sha256") != adapter_hashes:
            raise ValueError(f"adapter hash mismatch between decoding modes for {name}")
        if not item.get("rerank_adapter_hash_verified"):
            raise ValueError(f"reranker adapter hash was not verified for {name}")

        direct_cohort = cohort_hash(direct_dir / "predictions.jsonl")
        trie_cohort = cohort_hash(trie_dir / "predictions.jsonl")
        if direct_cohort != trie_cohort or direct_cohort != shared_cohort and shared_cohort is not None:
            raise ValueError(f"cohort identity mismatch for {name}")
        shared_cohort = direct_cohort
        archived_delta_pp = float(direct["em_percent"]) - float(item["direct_em_percent"])

        row = {
            "model": name,
            "cohort_count": 10000,
            "direct_em_percent": direct["em_percent"],
            "direct_in_list_percent": direct["in_list_percent"],
            "direct_seconds_per_question": direct["mean_seconds_per_question"],
            "direct_median_seconds_per_question": direct["median_seconds_per_question"],
            "direct_p95_seconds_per_question": direct["p95_seconds_per_question"],
            "direct_wall_seconds_including_load_io": direct["wall_seconds_including_load_and_io"],
            "trie_em_percent": trie["em_percent"],
            "trie_in_list_percent": trie["in_list_percent"],
            "trie_seconds_per_question": trie["mean_seconds_per_question"],
            "trie_median_seconds_per_question": trie["median_seconds_per_question"],
            "trie_p95_seconds_per_question": trie["p95_seconds_per_question"],
            "trie_wall_seconds_including_load_io": trie["wall_seconds_including_load_and_io"],
            "rerank_h1_percent": item["rerank_h1_percent"],
            "rerank_mrr_percent": item["rerank_mrr_percent"],
            "rerank_h3_percent": item["rerank_h3_percent"],
            "rerank_seconds_per_question": item["rerank_seconds_per_question"],
            "rerank_margin": rerank.get("mean_gold_vs_best_negative_margin"),
            "direct_em_delta_vs_archived_pp": archived_delta_pp,
            "adapter_model_sha256": adapter_hashes["adapter_model.safetensors"],
            "direct_summary": str(direct_dir / "summary.json"),
            "trie_summary": str(trie_dir / "summary.json"),
            "rerank_summary": item["rerank_summary"],
            "rerank_identity_adapter_hash_verified": rerank_identity.get("adapter_hash_verified", True),
        }
        rows.append(row)

    if len(rows) != 6:
        raise ValueError(f"expected 6 adapter rows, got {len(rows)}")
    args.output_dir.mkdir(parents=True, exist_ok=True)
    csv_path = args.output_dir / "decoding_mode_comparison.csv"
    with csv_path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    result = {
        "status": "pass",
        "cohort_count": 10000,
        "cohort_identity_sha256": shared_cohort,
        "direct_and_trie_prediction_cohorts_match": True,
        "all_trie_outputs_in_candidate_list": True,
        "all_adapter_hashes_match_across_direct_and_trie": True,
        "rerank_adapter_hashes_verified_in_source_audit": True,
        "speed_definition": "mean model.generate/scoring elapsed seconds per question; direct and trie decode-only timings exclude model load; wall timings include load and IO; rerank seconds use the archived 10-option scorer measurement",
        "models": rows,
    }
    (args.output_dir / "decoding_mode_comparison.json").write_text(
        json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    print(json.dumps({"status": "pass", "rows": len(rows), "cohort_sha256": shared_cohort,
                      "csv": str(csv_path)}, ensure_ascii=False, indent=2), flush=True)


if __name__ == "__main__":
    main()
