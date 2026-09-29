#!/usr/bin/env bash
set -euo pipefail
MODEL_PATH="${MODEL_PATH:?Set MODEL_PATH to a model or checkpoint directory}"
GPU_LIST="${GPU_LIST:-0}"
BENCHMARKS="${BENCHMARKS:-tempcompass mvbench egoschema videomme}"
OUTPUT_ROOT="${OUTPUT_ROOT:-sumground/evaluation/vqa/results/open_source_eval}"
IFS=',' read -ra gpus <<< "$GPU_LIST"
num_gpus="${#gpus[@]}"
for benchmark in $BENCHMARKS; do
  outdir="$OUTPUT_ROOT/$benchmark"
  mkdir -p "$outdir"
  for i in "${!gpus[@]}"; do
    CUDA_VISIBLE_DEVICES="${gpus[$i]}" python -m sumground.evaluation.vqa.eval_qwen25vl_allbench \
      --benchmark "$benchmark" \
      --model_path "$MODEL_PATH" \
      --output_dir "$outdir" \
      --curr_idx "$i" \
      --total_idx "$num_gpus" &
  done
  wait
done
python -m sumground.evaluation.vqa.summarize_results || true
