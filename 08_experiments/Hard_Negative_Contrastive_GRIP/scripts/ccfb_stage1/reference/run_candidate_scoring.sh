#!/usr/bin/env bash
set -euo pipefail

run_dir="$(cd "$(dirname "$0")" && pwd)"
experiment="$(cd "$run_dir/../../.." && pwd)"
grip="$(cd "$experiment/../RecurrentGRIP/v1_1_nell23k_first_2026-08-29/grip-exp" && pwd)"
source_run="$experiment/results/runs/ccfb_llama3_1_seed2026/fb15k237"
evaluation="$experiment/data/fb15k237/recurrent_relation_prediction_full.json"
python="$grip/.venv/bin/python"
exec >> "$run_dir/scoring.log" 2>&1

status() {
    printf '%s\t%s\n' "$(date --iso-8601=seconds)" "$1" > "$run_dir/status.tsv"
}
on_exit() {
    local rc=$?
    if (( rc != 0 )); then
        status "failed (exit $rc)"
    fi
}
trap on_exit EXIT

export CUDA_VISIBLE_DEVICES=0 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export PYTHONPATH="$grip:$experiment/src:$experiment/scripts"
export PYTHONDONTWRITEBYTECODE=1 TOKENIZERS_PARALLELISM=false
cd "$grip"

score() {
    local arm="$1"
    local adapter="$2"
    status "scoring $arm"
    printf '[%s] scoring %s\n' "$(date --iso-8601=seconds)" "$arm"
    local command=(
        "$python" -u "$experiment/scripts/ccfb_llama_runtime.py" test
        --adapter_dir "$adapter"
        --output_dir "$run_dir/$arm"
        --eval_file "$evaluation"
        --splits test --model_name llama3-8b
        --model_cache_dir "$grip/model_cache"
        --decode closed_set --gen_max_length 1000 --progress_every 100
    )
    printf '%q ' "${command[@]}"
    printf '\n'
    "${command[@]}"
}

score b1 "$source_run/b1/b1/adapter"
score soft_mix_1 "$source_run/soft_mix_1/listed/adapter"

if [[ -f "$run_dir/compare_candidate_scores.py" ]]; then
    status "comparing scored predictions"
    "$python" -u "$run_dir/compare_candidate_scores.py" "$experiment" "$run_dir"
else
    printf 'Both sets of candidate predictions are available for paired analysis.\n'
fi
status "candidate scoring complete"
