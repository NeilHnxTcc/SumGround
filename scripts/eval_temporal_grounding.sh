#!/usr/bin/env bash
set -euo pipefail
export PYTHONPATH=".:${PYTHONPATH:-}"
MODEL_PATH="${MODEL_PATH:?Set MODEL_PATH to a trained checkpoint directory}"
GPU_LIST="${GPU_LIST:-0}"
BENCHMARKS="${BENCHMARKS:-tacos:test charades_sta:test qvhighlights:val activitynet_captions:test}"
OUTPUT_ROOT="${OUTPUT_ROOT:-logs/eval/open_source_eval}"
PREPROCESSED_DATA_DIR="${PREPROCESSED_DATA_DIR:-}"
BATCH_SIZE="${BATCH_SIZE:-2}"
SUMMARY_INTERVAL_FRAME_NUM="${SUMMARY_INTERVAL_FRAME_NUM:-42}"
stage_yesno_suffix_text=$' Is the video related to the event? Answer yes or no directly. <|im_end|>\n<|im_start|>assistant\n'
IFS=',' read -ra gpus <<< "$GPU_LIST"
num_gpus="${#gpus[@]}"
for entry in $BENCHMARKS; do
  dataset="${entry%%:*}"
  split="${entry#*:}"
  outdir="$OUTPUT_ROOT/$dataset/$split"
  mkdir -p "$outdir"
  extra_preproc=()
  if [ -n "$PREPROCESSED_DATA_DIR" ]; then
    extra_preproc=(--preprocessed_data_dir "$PREPROCESSED_DATA_DIR")
  fi
  for i in "${!gpus[@]}"; do
    CUDA_VISIBLE_DEVICES="${gpus[$i]}" python evaluate.py \
      --model_base "$MODEL_PATH" \
      --batch_size "$BATCH_SIZE" \
      --curr_idx "$i" \
      --total_idx "$num_gpus" \
      --max_new_tokens 100 \
      --split "$split" \
      --datasets "$dataset" \
      --output_dir "$outdir" \
      --use_r1_thinking_prompt \
      --use_vllm_inference no \
      --use_nothink yes \
      --visual_compression yes \
      --explicit_timestamps yes \
      --video_first yes \
      --summary_text instruction \
      --summary_num -1 \
      --summary_interval_frame_num "$SUMMARY_INTERVAL_FRAME_NUM" \
      --use_hard_ceil yes \
      --enable_stage_yesno_gate yes \
      --stage_yesno_suffix_text "$stage_yesno_suffix_text" \
      --anchor_selection_strategy hybrid_yesno_topk \
      --anchor_min_window 3 \
      --anchor_visible_stage_num 3 \
      --keep_visible_vision_tokens yes \
      "${extra_preproc[@]}" &
  done
  wait
  model_name="$(basename "$OUTPUT_ROOT")"
  python src/vllm_inference/eval_benchmarks.py --model_name "$model_name" --split "$split" --dataset "$dataset" || true
  python src/vllm_inference/eval_anchor_stats.py --input_dir "$outdir" || true
done
