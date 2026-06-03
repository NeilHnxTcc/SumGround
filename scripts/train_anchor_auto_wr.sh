#!/usr/bin/env bash
set -euo pipefail

export TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD=1
export VLLM_USE_V1_ENGINE=0
export MKL_THREADING_LAYER=GNU
export MKL_SERVICE_FORCE_INTEL=1
export PYTHONPATH=".:${PYTHONPATH:-}"
export NCCL_DEBUG="${NCCL_DEBUG:-INFO}"
export NCCL_ASYNC_ERROR_HANDLING=1
export TORCH_DISTRIBUTED_DEBUG="${TORCH_DISTRIBUTED_DEBUG:-DETAIL}"
export PYTORCH_CUDA_ALLOC_CONF="${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}"
export DEBUG_MODE="${DEBUG_MODE:-true}"

MODEL_NAME_OR_PATH="${MODEL_NAME_OR_PATH:-Qwen/Qwen2.5-VL-7B-Instruct}"
OUTDIR="${OUTDIR:-outputs/checkpoints/stage_gate_suffix_yesno_anchor_rl_auto_wr}"
DEEPSPEED_CONFIG="${DEEPSPEED_CONFIG:-scripts/zero3_offload.json}"
NPROC_PER_NODE="${NPROC_PER_NODE:-8}"
MASTER_ADDR="${MASTER_ADDR:-127.0.0.1}"
MASTER_PORT="${MASTER_PORT:-12363}"

HYBRID_DATASETS="${HYBRID_DATASETS:-ego4d_naq,didemo,queryd,hirest_grounding,coin,momentor,youcook2}"
HYBRID_PER_DATASET_MAX_SAMPLES="${HYBRID_PER_DATASET_MAX_SAMPLES:-didemo:8000,coin:5000,youcook2:7000,queryd:5000,hirest_grounding:3500,momentor:7000,ego4d_naq:7000}"
HYBRID_CACHE_PATH="${HYBRID_CACHE_PATH:-None}"

mkdir -p "$OUTDIR"
export LOG_PATH="${OUTDIR}/log.txt"

stage_yesno_suffix_text=$' Is the video related to the event? Answer yes or no directly. <|im_end|>\n<|im_start|>assistant\n'

torchrun --nproc_per_node="$NPROC_PER_NODE" \
  --nnodes=1 \
  --node_rank=0 \
  --master_addr="$MASTER_ADDR" \
  --master_port="$MASTER_PORT" \
  src/open_r1/grpo_video_selective_grad_two_task_stage_gate_suffix_yesno_anchor_rl_auto_wr.py \
  --deepspeed "$DEEPSPEED_CONFIG" \
  --output_dir "$OUTDIR" \
  --model_name_or_path "$MODEL_NAME_OR_PATH" \
  --preprocessed_data_path "" \
  --train_data_path "data/unused_train.json" \
  --eval_data_path "data/unused_val.json" \
  --video_folder "data/videos" \
  --dataset_name all \
  --max_prompt_length 4500 \
  --max_completion_length 32 \
  --num_generations 8 \
  --per_device_train_batch_size 1 \
  --gradient_accumulation_steps "${GRADIENT_ACCUMULATION_STEPS:-2}" \
  --logging_steps 1 \
  --bf16 True \
  --torch_dtype bfloat16 \
  --data_seed 42 \
  --gradient_checkpointing false \
  --attn_implementation flash_attention_2 \
  --num_train_epochs "${NUM_TRAIN_EPOCHS:-2}" \
  --run_name "${RUN_NAME:-stage_gate_suffix_yesno_anchor_rl_auto_wr}" \
  --report_to "${REPORT_TO:-none}" \
  --save_steps "${SAVE_STEPS:-500}" \
  --save_only_model "${SAVE_ONLY_MODEL:-False}" \
  --use_vllm False \
  --vllm_tensor_parallel_size 1 \
  --stage 1 \
  --apply_off_policy_rollout False \
  --video_first True \
  --pure_for_accuracy False \
  --pure_for_CoT False \
  --enhance_off_policy 0 \
  --do_reward_transform False \
  --hard_case_no_off_policy False \
  --print_debug False \
  --visual_compression True \
  --explicit_timestamps True \
  --summary_text instruction \
  --summary_num 1 \
  --kl_beta 0.04 \
  --summary_version 6 \
  --use_new_summary_token False \
  --instruction_prefix False \
  --drop_the_summary_token False \
  --freeze_vision_model True \
  --enable_window_curriculum True \
  --group_by_video_duration True \
  --duration_bucket_size_multiplier 100 \
  --grow_ratio 2.0 \
  --base_window_frames 72 \
  --summary_interval_frame_num 42 \
  --max_summary_with_grad_num 8 \
  --use_origin_time True \
  --step_to_drop_video_with_grad 3000 \
  --max_block 20 \
  --writing_min_frame 30 \
  --writing_max_frame 42 \
  --reading_frame 42 \
  --reading_max_frame 600 \
  --hybrid_datasets "$HYBRID_DATASETS" \
  --hybrid_per_dataset_max_samples "$HYBRID_PER_DATASET_MAX_SAMPLES" \
  --hybrid_cache_path "$HYBRID_CACHE_PATH" \
  --enable_stage_yesno_gate True \
  --stage_yesno_suffix_text "$stage_yesno_suffix_text" \
  --anchor_reward_weight 0.1 \
  --grounding_loss_weight 1.0 \
  --anchor_visible_stage_num 5 \
  --anchor_selection_strategy hybrid_yesno_topk \
  --anchor_min_window 3 \
  --enable_stage_yesno_debug False \
  --keep_anchor_vision_tokens True \
  --short_moment_only True \
  --out_of_window_penalty_lambda 1.0 \
  --prompt_split False
