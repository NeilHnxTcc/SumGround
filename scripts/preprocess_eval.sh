#!/usr/bin/env bash
set -euo pipefail
MODEL_NAME_OR_PATH="${MODEL_NAME_OR_PATH:-Qwen/Qwen2.5-VL-7B-Instruct}"
NUM_WORKERS="${NUM_WORKERS:-8}"
OUTPUT_DIR="${OUTPUT_DIR:-data/preprocessed/eval}"
BENCHMARKS="${BENCHMARKS:-tacos:test ego4d_nlq:val qvhighlights:val activitynet_captions:test charades_sta:test}"
for entry in $BENCHMARKS; do
  dataset="${entry%%:*}"
  split="${entry#*:}"
  echo "[preprocess-eval] $dataset:$split"
  python -m sumground.data.preprocess --dataset "$dataset" --split "$split" --model_name "$MODEL_NAME_OR_PATH" --num_workers "$NUM_WORKERS" --output_dir "$OUTPUT_DIR"
done
