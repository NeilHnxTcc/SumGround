#!/usr/bin/env bash
set -euo pipefail
MODEL_NAME_OR_PATH="${MODEL_NAME_OR_PATH:-Qwen/Qwen2.5-VL-7B-Instruct}"
NUM_WORKERS="${NUM_WORKERS:-8}"
DATASETS="${DATASETS:-ego4d_naq didemo queryd hirest_grounding coin momentor youcook2}"
for dataset in $DATASETS; do
  echo "[preprocess] $dataset"
  python -m sumground.data.preprocess --dataset "$dataset" --model_name "$MODEL_NAME_OR_PATH" --num_workers "$NUM_WORKERS"
done
