# Copyright 2025 The HuggingFace Team. All rights reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

import numpy as np
import os
import re
from datetime import datetime
from dataclasses import dataclass, field
from typing import Optional
import gc

from datasets import load_dataset, load_from_disk, Dataset, DatasetDict
from transformers import Qwen2VLForConditionalGeneration

from math_verify import parse, verify
from src.open_r1.trainer import Qwen2VLGRPOTrainer_Video as Qwen2VLGRPOTrainer
#---------------------------------hnx-start---------------------------------

from transformers.trainer_utils import get_last_checkpoint

#---------------------------------hnx-end---------------------------------
from src.open_r1.trainer import Qwen2VLGRPOVLLMTrainer_Video as Qwen2VLGRPOVLLMTrainer

from trl import GRPOConfig, GRPOTrainer, ModelConfig, ScriptArguments, TrlParser, get_peft_config

from tqdm import tqdm
import torch
import json
import random

from src.open_r1.checkpoint_compat import enable_deepspeed_torch_load_compat

enable_deepspeed_torch_load_compat()



# #---------------------------------hnx-start---------------------------------
# # 为了应对无法继续训练的问题
# import torch

# try:
#     from deepspeed.runtime.zero.config import ZeroStageEnum
#     torch.serialization.add_safe_globals([ZeroStageEnum])
# except Exception:
#     pass

from videomind.dataset.hybrid import HybridDataset

from types import SimpleNamespace
from transformers import AutoProcessor, AutoConfig
# #---------------------------------hnx-end---------------------------------



@dataclass
class GRPOScriptArguments(ScriptArguments):
    """
    Script arguments for the GRPO training script.

    Args:
        reward_funcs (`list[str]`):
            List of reward functions. Possible values: 'iou', 'format'.
    """

    reward_funcs: list[str] = field(
        default_factory=lambda: ["iou", "format"],
        metadata={"help": "List of reward functions. Possible values: 'iou', 'format'"},
    )
    max_pixels: Optional[int] = field(
        default=12845056,
        metadata={"help": "Maximum number of pixels for the image"},
    )
    min_pixels: Optional[int] = field(
        default=3136,
        metadata={"help": "Minimum number of pixels for the image"},
    )

    train_data_path: str = field(
        default="/share/wy/Video/Charades/charades_annotation/train.json",
        metadata={"help": "Path to the training data JSON file."},
    )
    eval_data_path: str = field(
        default="/share/wy/Video/Charades/charades_annotation/val.json",
        metadata={"help": "Path to the evaluation data JSON file."},
    )

    video_folder: str = field(
        default="/share/wy/Video/Charades/Charades_v1",  # Replace with your actual video folder path
        metadata={"help": "Path to the folder containing video files."},
    )
    preprocessed_data_path: Optional[str] = field( # Add preprocessed_data_path argument
        default="",
        metadata={"help": "Path to the preprocessed dataset directory. If provided, load preprocessed data instead of raw videos."},
    )
    # 添加 vLLM tensor parallel size 参数
    vllm_tensor_parallel_size: Optional[int] = field(
        default=1,
        metadata={"help": "Tensor parallel size for vLLM. Set to > 1 to use multiple GPUs for vLLM inference."},
    )
    # 添加stage信息
    stage: Optional[int] = field(
        default= 1,
        metadata={"help": "Stage of the training. Possible values: 1, 2"},
    )
    apply_off_policy_rollout: Optional[bool] = field(
        default=False,
        metadata={"help": "Whether to apply off-policy rollout. Possible values: True, False"},
    )
    video_first: Optional[bool] = field(
        default=False,
        metadata={"help": "Whether to put the video first. Possible values: True, False"},
    )
    prompt_split: Optional[bool] = field(
        default=False,
        metadata={"help": "Split prompt into Part1 (before video) and Part2 (after video). Only effective when video_first=False."},
    )
    pure_for_accuracy: Optional[bool] = field(
        default=False,
        metadata={"help": "Whether to use pure for accuracy. Possible values: True, False"},
    )
    pure_for_CoT: Optional[bool] = field(
        default=False,
        metadata={"help": "Whether to use pure for CoT. Possible values: True, False"},
    )
    enhance_off_policy: Optional[int] = field(
        default=0,
        metadata={"help": "The ratio to enhance the off policy rollout. Possible values: 0, 1, 2, 3, 4, 5, 6, 7, 8"},
    )
    do_reward_transform: Optional[bool] = field(
        default=True,
        metadata={"help": "Whether to transform the reward. Possible values: True, False"},
    )
    hard_case_no_off_policy: Optional[bool] = field(
        default=False,
        metadata={"help": "Whether to apply off-policy rollout for hard cases. Possible values: True, False"},
    )
    print_debug: Optional[bool] = field(
        default=False,
        metadata={"help": "Whether to print debug information. Possible values: True, False"},
    )
    visual_compression: Optional[bool] = field(
        default=False,
        metadata={"help": "Whether to use visual compression. Possible values: True, False"},
    )
    explicit_timestamps: Optional[bool] = field(
        default=False,
        metadata={"help": "Whether to use explicit timestamps. Possible values: True, False"},
    )
    summary_text: Optional[str] = field(
        default="Summarize the video clip.",
        metadata={"help": "The text to summarize the video clip."},
    )
    summary_num: Optional[int] = field(
        default=0,
        metadata={"help": "The number of summaries to generate."},
    )
    kl_beta: Optional[float] = field(
        default=-1.0,
        metadata={"help": "The beta for the KL divergence."},
    )
    summary_version: Optional[int] = field(
        default=1,
        metadata={"help": "The version of the summary."},
    )
    use_new_summary_token: Optional[bool] = field(
        default=False,
        metadata={"help": "Whether to use new summary token. Possible values: True, False"},
    )
    instruction_prefix: Optional[bool] = field(
        default=False,
        metadata={"help": "Whether to use instruction prefix. Possible values: True, False"},
    )
    drop_the_summary_token: Optional[bool] = field(
        default=False,
        metadata={"help": "Whether to drop the summary token. Possible values: True, False"},
    )
    freeze_vision_model: Optional[bool] = field(
        default=False,
        metadata={"help": "Whether to freeze the vision model. Possible values: True, False"},
    )
    enable_window_curriculum: Optional[bool] = field(
        default=False,
        metadata={"help": "Whether to enable window curriculum. Possible values: True, False"},
    )
    group_by_video_duration: Optional[bool] = field(
        default=True,
        metadata={"help": "Whether to bucket samples by video duration so durations are closer across ranks each step."},
    )
    duration_bucket_size_multiplier: Optional[int] = field(
        default=50,
        metadata={"help": "Larger values increase randomness but reduce duration similarity. Typical: 20~100."},
    )
    grow_ratio: Optional[float] = field(
        default=30.0,
        metadata={"help": "The number of seconds to grow the window. Possible values: 30.0, 60.0, 90.0, 120.0, 150.0, 180.0, 210.0, 240.0, 270.0, 300.0"},
    )
    base_window_frames: Optional[int] = field(
        default=60,
        metadata={"help": "The base number of frames for curriculum window cropping."},
    )
    base_window_sec: Optional[float] = field(
        default=None,
        metadata={"help": "Deprecated. Use --base_window_frames instead."},
    )
    grow_every_steps: Optional[int] = field(
        default=50,
        metadata={"help": "The number of steps to grow the window. Possible values: 50, 100, 150, 200, 250, 300"},
    )

    summary_interval_frame_num: Optional[int] = field(
        default=30,
        metadata={"help": "The number of frames to summarize the video clip."},
    )
    max_summary_with_grad_num: Optional[int] = field(
        default=None,
        metadata={"help": "Maximum number of stages whose summary tokens keep gradient. "
                  "GT-related stages are prioritised; remaining budget is filled randomly. "
                  "None or <=0 means no limit (all summary tokens keep gradient)."},
    )
    step_to_drop_video_with_grad: Optional[int] = field(
        default=None,
        metadata={"help": "After this training step, drop vision encoder gradient (grad_stage_set becomes empty) "
                  "and only keep summary token gradient (summary_grad_stage_set). "
                  "None means never drop."},
    )
    use_origin_time: Optional[bool] = field(
        default=True,
        metadata={"help": "When True, keep original GT label and use time_offset for timestamps; when False, remap GT label to cropped video time."},
    )
    max_block: Optional[int] = field(
        default=10,
        metadata={"help": "Maximum number of blocks for reading task summary_num calculation. summary_num = min(max_block, ceil(video_duration_sec / 50.0))."},
    )
    writing_min_frame: Optional[int] = field(
        default=None,
        metadata={"help": "Minimum number of frames for writing task window. If None, fallback to summary_interval_frame_num."},
    )
    writing_max_frame: Optional[int] = field(
        default=None,
        metadata={"help": "Maximum number of frames for writing task window. If None, fallback to summary_interval_frame_num."},
    )
    reading_frame: Optional[int] = field(
        default=None,
        metadata={"help": "Number of frames per block for reading task. If None, fallback to summary_interval_frame_num."},
    )
    hybrid_datasets: Optional[str] = field(
        default="ego4d_naq,didemo,queryd,hirest_grounding,coin,momentor,youcook2",
        metadata={"help": "Comma-separated list of dataset keys for HybridDataset, e.g. 'ego4d_naq,didemo,queryd'."},
    )
    hybrid_per_dataset_max_samples: Optional[str] = field(
        default="didemo:8000,coin:5000,youcook2:5000,queryd:5000,hirest_grounding:3500,momentor:7000,ego4d_naq:6000",
        metadata={"help": "Per-dataset max sample limits, format: 'name1:num1,name2:num2,...'. Datasets not listed won't be downsampled."},
    )
    hybrid_cache_path: Optional[str] = field(
        default=None,
        metadata={"help": "Path for HybridDataset cache file. If 'None' or empty, uses default path."},
    )
    reading_max_frame: Optional[int] = field(
        default=800,
        metadata={"help": "Maximum GT moment length (seconds). Samples with GT moment longer than this are discarded (skip_supervision=True)."},
    )
    enable_stage_yesno_gate: Optional[bool] = field(
        default=True,
        metadata={"help": "Whether to enable stage-level yes/no suffix gating."},
    )
    stage_yesno_suffix_text: Optional[str] = field(
        default=" Is the video related to the event?<|im_end|><|im_start|>assistant",
        metadata={"help": "Suffix prompt appended after each summary block for stage yes/no prediction."},
    )
    min_candidate_stage: Optional[int] = field(
        default=4,
        metadata={"help": "Minimum candidate stage window size for stage yes/no gating."},
    )
    max_candidate_stage: Optional[int] = field(
        default=8,
        metadata={"help": "Maximum candidate stage window size for stage yes/no gating."},
    )
    anchor_selection_strategy: Optional[str] = field(
        default="centered",
        metadata={"help": "Strategy for choosing visible stages around the anchor during rollout. "
                          "'centered' (legacy): fixed-size window centered on argmax, size equal to "
                          "max_candidate_stage. "
                          "'hybrid_yesno_topk': expand from argmax to contiguous positive (yes-no>0) "
                          "neighbors (natural termination at first non-positive neighbor). If the "
                          "positive block is smaller than anchor_min_window, fall back to the best "
                          "contiguous top-anchor_min_window block containing argmax. max_candidate_stage "
                          "is ignored under this strategy."},
    )
    anchor_min_window: Optional[int] = field(
        default=4,
        metadata={"help": "Minimum visible-window size for the hybrid_yesno_topk strategy "
                          "(fallback floor when the positive block is too small). "
                          "Ignored when anchor_selection_strategy='centered'."},
    )
    anchor_reward_weight: Optional[float] = field(
        default=0.1,
        metadata={"help": "Weight for anchor reward in total_reward = grounding_reward + anchor_weight * anchor_reward."},
    )
    grounding_loss_weight: Optional[float] = field(
        default=1.0,
        metadata={"help": "Weight for grounding (temporal) loss. Set to 0 to train only anchor RL."},
    )
    anchor_visible_stage_num: Optional[int] = field(
        default=5,
        metadata={"help": "Number of visible stages centered around the sampled anchor stage."},
    )
    enable_stage_yesno_debug: Optional[bool] = field(
        default=False,
        metadata={"help": "Whether to print stage yes/no debug variables."},
    )
    keep_anchor_vision_tokens: Optional[bool] = field(
        default=False,
        metadata={"help": "Whether to keep anchor stage vision tokens (including vision_start and vision_end) in the KV cache."},
    )
    short_moment_only: Optional[bool] = field(
        default=False,
        metadata={"help": "Sub-option of keep_anchor_vision_tokens. When True, only keep anchor vision tokens "
                          "when the positive window around best anchor has not expanded (size <= 1, i.e. short moment)."},
    )
    out_of_window_penalty_lambda: Optional[float] = field(
        default=0.3,
        metadata={"help": "Lambda for out-of-window penalty. Penalizes predictions extending beyond the visible stage window. "
                  "R = R_IoU * (1 - lambda * P_out), where P_out is the fraction of prediction outside the visible window. "
                  "0.0 disables the penalty."},
    )

def merge_intervals(intervals):
    """Merge overlapping intervals into non-overlapping intervals.
    Copied from eval_benchmarks.py for training-evaluation consistency.
    """
    if not intervals:
        return []
    sorted_intervals = sorted(intervals, key=lambda x: x[0])
    merged = [list(sorted_intervals[0])]
    for start, end in sorted_intervals[1:]:
        if start <= merged[-1][1]:
            merged[-1][1] = max(merged[-1][1], end)
        else:
            merged.append([start, end])
    return merged


def compute_IoU_multi_span(pred, gt):
    """Compute IoU supporting multi-window GT (e.g. QVHighlights).

    For multi-window GT: IoU(P, g_1 ∪ g_2 ∪ … ∪ g_n)
    Copied from eval_benchmarks.py for training-evaluation consistency.

    Args:
        pred: [start, end] single predicted window.
        gt: either (start, end) tuple for single span,
            or list of [start, end] pairs for multi-span.
    Returns:
        float: IoU score.
    """
    # Normalize inputs to list-of-lists format
    if isinstance(gt, tuple):
        gt = [list(gt)]
    elif isinstance(gt, list) and len(gt) > 0 and not isinstance(gt[0], (list, tuple)):
        gt = [gt]

    pred = [list(pred)]

    # Merge GT windows into non-overlapping union intervals
    gt_merged = merge_intervals([list(g) for g in gt])
    pred_merged = merge_intervals([list(p) for p in pred])

    # Compute intersection using two-pointer sweep
    intersection = 0.0
    i, j = 0, 0
    while i < len(pred_merged) and j < len(gt_merged):
        inter_left = max(pred_merged[i][0], gt_merged[j][0])
        inter_right = min(pred_merged[i][1], gt_merged[j][1])
        if inter_left < inter_right:
            intersection += inter_right - inter_left
        if pred_merged[i][1] < gt_merged[j][1]:
            i += 1
        else:
            j += 1

    pred_total = sum(p[1] - p[0] for p in pred_merged)
    gt_total = sum(g[1] - g[0] for g in gt_merged)
    union = pred_total + gt_total - intersection

    if union <= 0:
        return 0.0
    return intersection / union


def parse_timestamp_output(output_string):
    """Parses timestamp output, similar to the example code."""
    # 1. Find all <answer>...</answer> blocks.
    answer_matches = re.findall(r"<answer>(.*?)</answer>", output_string, re.DOTALL)

    if not answer_matches:
        return None  # No <answer> tags found.

    # 2. Use the content of the *last* <answer> block.
    last_answer_content = answer_matches[-1]
    # print('last_answer_content:', last_answer_content)

    matches = re.findall(r"(\d+\.?\d*) (to|and) (\d+\.?\d*)", last_answer_content, re.IGNORECASE)
    if not matches:
        return None
    last_match = matches[-1]
    start_time = float(last_match[0])
    end_time = float(last_match[2])
    return start_time, end_time

def iou_timestamp_reward_stage1(completions, solution, durations, **kwargs): # Modified reward function name and arguments
    """Reward function that calculates IoU between predicted and ground truth timestamps.
    Supports multi-span GT (e.g. QVHighlights) using union IoU consistent with eval_benchmarks.py.
    """
    rewards = []
    current_time = datetime.now().strftime("%d-%H-%M-%S-%f")
    for content, sol, duration in zip(completions, solution, durations):
        reward = 0.0
        parsed_times = parse_timestamp_output(content)
        start_time, end_time = 0, 0
        if parsed_times:
            start_time, end_time = parsed_times
            # Use multi-span aware IoU (works for both single and multi-span GT)
            reward = compute_IoU_multi_span([start_time, end_time], sol)

        rewards.append(reward)

        if os.getenv("DEBUG_MODE") == "true":
            log_path = os.getenv("LOG_PATH")
            with open(log_path, "a") as f:
                f.write(f"pred second: {str(start_time)}, {str(end_time)}\n")
                f.write(f"gt: {sol}\n")
                f.write(f"------------- {current_time} IoU reward: {reward} -------------\n")

    return rewards



def iou_timestamp_reward_stage2(completions, solution, durations, **kwargs): # Modified reward function name and arguments
    """Reward function that calculates IoU between predicted and ground truth timestamps.
    Supports multi-span GT (e.g. QVHighlights) using union IoU consistent with eval_benchmarks.py.
    """
    rewards = []
    current_time = datetime.now().strftime("%d-%H-%M-%S-%f")
    for content, sol, duration in zip(completions, solution, durations):
        reward = 0.0
        parsed_times = parse_timestamp_output(content)
        start_time, end_time = 0, 0
        if parsed_times:
            start_time, end_time = parsed_times
            # Use multi-span aware IoU (works for both single and multi-span GT)
            reward = compute_IoU_multi_span([start_time, end_time], sol)

        rewards.append(reward)

        if os.getenv("DEBUG_MODE") == "true":
            log_path = os.getenv("LOG_PATH")
            with open(log_path, "a") as f:
                f.write(f"pred second: {str(start_time)}, {str(end_time)}\n")
                f.write(f"gt: {sol}\n")
                f.write(f"------------- {current_time} IoU reward: {reward} -------------\n")
    return rewards


#---------------------------------hnx-start---------------------------------
def format_reward(completions, **kwargs):
    """Reward function that checks if the completion has a specific format."""
    pattern = re.compile(r'<think>.*?</think>\s*<answer>.*?</answer>', re.DOTALL)
    matches = [re.fullmatch(pattern, content.strip()) for content in completions]
    # print('matches:', matches)
    # return [1.0 if match else 0.0 for match in matches]
    return [0.0 for match in matches]

# def format_reward(completions, **kwargs):
#     """Reward function that checks if the completion has a specific format."""
#     pattern = re.compile(r'<answer>.*?</answer>', re.DOTALL)
#     matches = [re.fullmatch(pattern, content.strip()) for content in completions]
#     print('matches:', matches)
#     return [1.0 if match else 0.0 for match in matches]  

import torch
from contextlib import suppress
from transformers import TrainerCallback
import os

# ------------------------------ CUDA allocator diagnostics / cleanup ------------------------------
# This is intentionally conservative: calling empty_cache() too often hurts perf.
def mem_snapshot(device: Optional[int] = None):
    if not torch.cuda.is_available():
        return None
    if device is None:
        device = torch.cuda.current_device()
    free_b, total_b = torch.cuda.mem_get_info(device)
    stats = torch.cuda.memory_stats(device)

    reserved = stats.get("reserved_bytes.all.current", 0)
    allocated = stats.get("allocated_bytes.all.current", 0)
    inactive_split = stats.get("inactive_split_bytes.all.current", 0)

    cached = max(reserved - allocated, 0)
    print(f"free_b: {free_b}, total_b: {total_b}, reserved: {reserved}, allocated: {allocated}, cached: {cached}, inactive_split: {inactive_split}")
    return {
        "free_gb": free_b / 1024**3,
        "total_gb": total_b / 1024**3,
        "reserved_gb": reserved / 1024**3,
        "allocated_gb": allocated / 1024**3,
        "cached_gb": cached / 1024**3,
        "inactive_split_gb": inactive_split / 1024**3,
        "pressure": float(reserved) / max(float(total_b), 1.0),
        "frag_ratio": float(inactive_split) / max(float(reserved), 1.0),
    }


def maybe_cleanup(
    retries: Optional[int] = None,
    *,
    free_gb_th: float = 2.0,
    cached_gb_th: float = 1.0,
    frag_ratio_th: float = 0.15,
    pressure_th: float = 0.92,
):
    """
    Returns:
      - (False, snapshot) if no cleanup was performed
      - (True, (before, after)) if cleanup happened
    """
    s = mem_snapshot()
    if s is None:
        return False, None

    danger = (
        (s["free_gb"] < free_gb_th)
        or ((s["cached_gb"] > cached_gb_th) and (s["frag_ratio"] > frag_ratio_th))
        or ((s["pressure"] > pressure_th) and (s["frag_ratio"] > (frag_ratio_th * 0.66)))
        or (retries is not None and retries > 50)
    )

    if not danger:
        return False, s

    # Optional-but-recommended: keep ranks in sync so we don't create long stragglers on cleanup.
    if torch.distributed.is_available() and torch.distributed.is_initialized():
        torch.distributed.barrier()

    gc.collect()
    torch.cuda.synchronize()
    torch.cuda.empty_cache()
    # torch.cuda.ipc_collect()  # optional; can help with multi-proc caching, but adds overhead

    if torch.distributed.is_available() and torch.distributed.is_initialized():
        torch.distributed.barrier()

    s2 = mem_snapshot()

    return True, (s, s2)


class CUDAMemCallback(TrainerCallback):
    def __init__(
        self,
        every_steps: int = 1,
        *,
        do_cleanup: bool = False,
        cleanup_every_steps: int = 1,
        free_gb_th: float = 2.0,
        cached_gb_th: float = 1.0,
        frag_ratio_th: float = 0.15,
        pressure_th: float = 0.92,
    ):
        self.every_steps = every_steps
        self.do_cleanup = do_cleanup
        self.cleanup_every_steps = cleanup_every_steps
        self.free_gb_th = free_gb_th
        self.cached_gb_th = cached_gb_th
        self.frag_ratio_th = frag_ratio_th
        self.pressure_th = pressure_th

    def on_step_begin(self, args, state, control, **kwargs):
        # 让 peak 统计只覆盖当前 optimizer step
        if torch.cuda.is_available():
            torch.cuda.reset_peak_memory_stats()

    def on_step_end(self, args, state, control, **kwargs):
        # on_step_end 对应的是 optimizer step 结束（global_step 会递增）
        if not torch.cuda.is_available():
            return
        if self.every_steps <= 0 or (state.global_step % self.every_steps != 0):
            return
        rank = int(os.getenv("RANK", "-1"))
        torch.cuda.synchronize()
        a = torch.cuda.memory_allocated() / 1024**3
        r = torch.cuda.memory_reserved() / 1024**3
        ma = torch.cuda.max_memory_allocated() / 1024**3
        mr = torch.cuda.max_memory_reserved() / 1024**3

        stats = torch.cuda.memory_stats()
        inactive = stats["inactive_split_bytes.all.current"] / 1024**3
        retries  = stats.get("num_alloc_retries", 0)

        print(f"[mem][rank {rank}][step_end {state.global_step}] alloc={a:.2f}G reserved={r:.2f}G max_alloc={ma:.2f}G max_reserved={mr:.2f}G inactive={inactive:.2f}G retries={retries}")

        if self.do_cleanup and (self.cleanup_every_steps > 0) and (state.global_step % self.cleanup_every_steps == 0):
            did, info = maybe_cleanup(
                retries,
                free_gb_th=self.free_gb_th,
                cached_gb_th=self.cached_gb_th,
                frag_ratio_th=self.frag_ratio_th,
                pressure_th=self.pressure_th,
            )
            if did:
                before, after = info
                print(
                    f"[mem][rank {rank}][cleanup {state.global_step}] "
                    f"before free={before['free_gb']:.2f}G reserved={before['reserved_gb']:.2f}G "
                    f"cached={before['cached_gb']:.2f}G inactive={before['inactive_split_gb']:.2f}G "
                    f"pressure={before['pressure']:.3f} frag={before['frag_ratio']:.3f} "
                    f"-> after free={after['free_gb']:.2f}G reserved={after['reserved_gb']:.2f}G "
                    f"cached={after['cached_gb']:.2f}G inactive={after['inactive_split_gb']:.2f}G "
                    f"pressure={after['pressure']:.3f} frag={after['frag_ratio']:.3f}"
                )

#---------------------------------hnx-end---------------------------------

reward_funcs_registry_stage1 = {
    "iou": iou_timestamp_reward_stage1, # Modified registry to use iou_timestamp_reward
    "format": format_reward,
}

reward_funcs_registry_stage2 = {
    "iou": iou_timestamp_reward_stage2, # Modified registry to use iou_timestamp_reward
    "format": format_reward,
}
QUESTION_TEMPLATE = """To accurately pinpoint the event "[EVENT]" in the video, determine the precise time period of the event.

Output your thought process within the <think> </think> tags, including analysis with either specific timestamps (xx.xx) or time ranges (xx.xx to xx.xx) in <timestep> </timestep> tags.

Then, provide the start and end times (in seconds, precise to two decimal places) in the format "start time to end time" within the <answer> </answer> tags. For example: "12.54 to 17.83"."""

def _unwrap_model(m):
    # deepspeed/accelerate wrapper
    if hasattr(m, "module"):
        m = m.module
    # peft wrapper (if enabled)
    if hasattr(m, "get_base_model"):
        try:
            m = m.get_base_model()
        except Exception:
            pass
    # some peft models expose base_model.model
    if hasattr(m, "base_model") and hasattr(m.base_model, "model"):
        m = m.base_model.model
    return m


def freeze_vision_encoder(model):
    m = _unwrap_model(model)

    # Qwen2.5-VL / Qwen2-VL: vision encoder is usually `m.visual`
    visual = getattr(m, "visual", None)
    if visual is None:
        raise RuntimeError(f"Cannot find vision encoder attr `visual` in model: {type(m)}")

    visual.eval()  # optional but recommended when frozen
    for p in visual.parameters():
        p.requires_grad_(False)

    # # (optional) print a quick check
    # trainable = sum(p.numel() for p in m.parameters() if p.requires_grad)
    # total = sum(p.numel() for p in m.parameters())
    # print(f"[HNX debug] trainable: {trainable}, total: {total}")
    # import pdb; pdb.set_trace()
    # print(f"[freeze_vision_encoder] trainable/total = {trainable}/{total} ({trainable/total:.4%})")

    for n, p in m.named_parameters():
        if n.startswith("visual"):
            if p.requires_grad:
                print("NOT frozen:", n)
                break
    else:
        print("All visual params frozen ✅")


def load_json_dataset(train_data_path, eval_data_path, video_folder, preprocessed_data_path=None): # Modified to accept preprocessed_data_path
    def create_dataset_from_json(file_path, split_name):
        with open(file_path, 'r') as f:
            data = json.load(f)
        examples = []
        for video_id, video_data in tqdm(data.items()):
            for sentence_id, (timestamps, sentence) in enumerate(zip(video_data['timestamps'], video_data['sentences'])):
                sentence = sentence.strip().lower()
                if sentence.endswith("."):
                    sentence = sentence[:-1]
                video_filename_base = video_id
                video_path = video_data.get('video_path', None)
                if video_path is None:
                    for ext in ['mp4', 'mkv', 'webm']:
                        candidate_path = os.path.join(video_folder, f"{video_filename_base}.{ext}")
                        if os.path.isfile(candidate_path):
                            video_path = candidate_path
                            break
                    if video_path is None:
                        print(f"Warning: Video file not found for ID: {video_id}")
                        continue
                    preprocessed_name = f"{video_id}_{sentence_id}"
                else:
                    preprocessed_name = f"{video_id}"
                example = {
                    "problem": sentence,
                    "solution": (timestamps[0], timestamps[1]),
                    "video_path": video_path,
                    "durations": video_data['duration'],
                    "preprocessed_path": "" # Initialize preprocessed_path as None
                }
                if preprocessed_data_path != "": # If preprocessed data path is provided, construct the path
                    example["preprocessed_path"] = os.path.join(preprocessed_data_path, split_name, preprocessed_name)
                examples.append(example)

        random.shuffle(examples)
        print(len(examples))
        print(examples[:5])
        dataset = Dataset.from_list(examples)

        def __getitem__(self, idx): # Define getitem within the scope where dataset is available
            example = dataset[idx]

            # return example
            data_to_return = {k: v for k, v in example.items()} # Create a copy to avoid modifying original dataset

            # print(data_to_return)
            # print("preprocessed_path:", example["preprocessed_path"])
            if example["preprocessed_path"] != "": # Check if preprocessed path exists
                try:
                    # data_to_return["image_inputs"] = [torch.load(os.path.join(example["preprocessed_path"][0], "image_inputs.pt"))]
                    data_to_return["video_inputs"] = [torch.load(os.path.join(example["preprocessed_path"][0], "video_inputs.pt"))]
                    with open(os.path.join(example["preprocessed_path"][0], "video_kwargs.json"), 'r') as f:
                        data_to_return["video_kwargs"] = [json.load(f)]
                    data_to_return["use_preprocessed"] = [True] # Flag to indicate preprocessed data is used
                except Exception as e:
                    print(f"Warning: Error loading preprocessed data from {example['preprocessed_path'][0]}, falling back to video_path. Error: {e}")
                    data_to_return["use_preprocessed"] = [False] # Fallback to video_path if loading fails
            else:
                data_to_return["use_preprocessed"] = [False] #  No preprocessed data to use or path invalid

            return data_to_return

        dataset.__getitem__ = __getitem__.__get__(dataset, Dataset) # Bind getitem to the dataset

        return dataset

    train_dataset = create_dataset_from_json(train_data_path, "train")
    eval_dataset = create_dataset_from_json(eval_data_path, "eval")
    return DatasetDict({"train": train_dataset, "eval": eval_dataset})

def main(script_args, training_args, model_args):

    # # Load the dataset
    # dataset = load_dataset(script_args.dataset_name, name=script_args.dataset_config)

    # Load the dataset, now handles both raw and preprocessed data
    # dataset = load_json_dataset(
    #     script_args.train_data_path,
    #     script_args.eval_data_path,
    #     script_args.video_folder,
    #     script_args.preprocessed_data_path # Pass preprocessed_data_path
    # )

    # Format into conversation
    # QUESTION_TEMPLATE = "{Question}  Output the thinking process in <think> </think> and final answer (number) in <answer> </answer> tags."

    # def make_conversation_image(example):
    #     return {
    #         "prompt": [
    #             {
    #                 "role": "user",
    #                 "content": [
    #                     {"type": "image"},
    #                     {"type": "text", "text": QUESTION_TEMPLATE.format(Question=example["problem"])},
    #                 ],
    #             },
    #         ],
    #     }

    #---------------------------------hnx-start---------------------------------
    # trainer_cls = Qwen2VLGRPOTrainer if not training_args.use_vllm else Qwen2VLGRPOVLLMTrainer_Video
    # trainer_cls = Qwen2VLGRPOTrainer_Video_HNX 
    if script_args.summary_num != 0:
        if script_args.summary_version == 2:
            from hnx_code.my_qwen_function_v2 import replace_sample
            from hnx_code.my_timelabel_function_v2 import replace_timelabel
            from src.open_r1.trainer import Qwen2VLGRPOTrainer_Video_HNX_V2
            trainer_cls = Qwen2VLGRPOTrainer_Video_HNX_V2
            print("[INFO] Using summary version 2: 1 vision start & 1 vision end")
        elif script_args.summary_version == 3:
            from hnx_code.my_qwen_function_v3 import replace_sample
            from hnx_code.my_timelabel_function_v3 import replace_timelabel
            from src.open_r1.trainer import Qwen2VLGRPOTrainer_Video_HNX_V3
            trainer_cls = Qwen2VLGRPOTrainer_Video_HNX_V3
            print("[INFO] Using summary version 3: N vision start & N vision end")
        elif script_args.summary_version == 4:
            from hnx_code.my_qwen_function_v4 import replace_sample
            from hnx_code.my_timelabel_function_v4 import replace_timelabel
            from src.open_r1.trainer import Qwen2VLGRPOTrainer_Video_HNX_V4
            trainer_cls = Qwen2VLGRPOTrainer_Video_HNX_V4
            print("[INFO] Using summary version 4: 1 vision start & N vision end")
        elif script_args.summary_version == 5:
            from hnx_code.my_qwen_function_v5 import replace_sample
            from hnx_code.my_timelabel_function_v5 import replace_timelabel
            from src.open_r1.trainer import Qwen2VLGRPOTrainer_Video_HNX_V5
            trainer_cls = Qwen2VLGRPOTrainer_Video_HNX_V5
            print("[INFO] Using summary version 5: 1 vision start & 1 vision end")

        elif script_args.summary_version == 6:
            from hnx_code.my_qwen_function_v6_stage_gate_suffix_yesno_anchor_rl import replace_sample_k_stage_parallel as replace_sample
            from hnx_code.my_timelabel_function_v6_offset_stage_gate_suffix_yesno import replace_timelabel
            from src.open_r1.trainer.grpo_trainer_video_hnx_v6_selective_grad_two_task_stage_gate_suffix_yesno_anchor_rl_auto_wr import (
                Qwen2VLGRPOTrainer_Video_HNX_V6_K_STAGE_PARALLEL,
            )
            trainer_cls = Qwen2VLGRPOTrainer_Video_HNX_V6_K_STAGE_PARALLEL
            print("[INFO] Using summary version 6 stage_gate_suffix_yesno_anchor_rl_auto_wr trainer")
        else:
            raise ValueError(f"Invalid summary version: {script_args.summary_version}")
    else:
        from hnx_code.my_qwen_function import replace_sample
        from hnx_code.my_timelabel_function import replace_timelabel
        from src.open_r1.trainer import Qwen2VLGRPOTrainer_Video_HNX
        trainer_cls = Qwen2VLGRPOTrainer_Video_HNX

    #---------------------------------hnx-start---------------------------------
    if script_args.visual_compression:
        replace_sample()
    
    if script_args.explicit_timestamps:
        replace_timelabel()
    #---------------------------------hnx-end---------------------------------




    if trainer_cls is None:
        print("trainer_cls is None")
        import pdb; pdb.set_trace()

    #---------------------------------hnx-end---------------------------------

    print("using: ", trainer_cls)

    # from peft import LoraConfig, get_peft_model
 
    # lora_config = LoraConfig(
    #     task_type="CAUSAL_LM",
    #     target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
    #     inference_mode=False,
    #     r=64,
    #     lora_alpha=16,
    #     lora_dropout=0.05,
    #     bias="none",
    # )
    



    training_args.vllm_tensor_parallel_size = script_args.vllm_tensor_parallel_size

    # 添加stage信息 到 training_args
    training_args.stage = script_args.stage
    training_args.apply_off_policy_rollout = script_args.apply_off_policy_rollout
    training_args.video_first = script_args.video_first
    training_args.prompt_split = script_args.prompt_split
    training_args.pure_for_accuracy = script_args.pure_for_accuracy
    training_args.pure_for_CoT = script_args.pure_for_CoT
    training_args.enhance_off_policy = script_args.enhance_off_policy
    training_args.do_reward_transform = script_args.do_reward_transform
    training_args.hard_case_no_off_policy = script_args.hard_case_no_off_policy
    training_args.print_debug = script_args.print_debug
    training_args.visual_compression = script_args.visual_compression
    training_args.explicit_timestamps = script_args.explicit_timestamps
    training_args.summary_text = script_args.summary_text
    training_args.summary_num = script_args.summary_num
    training_args.kl_beta = script_args.kl_beta
    training_args.use_new_summary_token = script_args.use_new_summary_token
    training_args.instruction_prefix = script_args.instruction_prefix
    training_args.drop_the_summary_token = script_args.drop_the_summary_token
    training_args.enable_window_curriculum = script_args.enable_window_curriculum
    training_args.group_by_video_duration = script_args.group_by_video_duration
    training_args.duration_bucket_size_multiplier = script_args.duration_bucket_size_multiplier
    training_args.grow_ratio = script_args.grow_ratio
    base_window_frames = script_args.base_window_frames
    training_args.reading_max_frame = script_args.reading_max_frame
    if script_args.base_window_sec is not None:
        try:
            # Backward compatibility for old scripts using seconds.
            base_window_frames = int(round(float(script_args.base_window_sec) * 2.0))
        except (TypeError, ValueError):
            pass
    training_args.base_window_frames = base_window_frames
    training_args.grow_every_steps = script_args.grow_every_steps
    training_args.summary_interval_frame_num = script_args.summary_interval_frame_num
    training_args.max_summary_with_grad_num = script_args.max_summary_with_grad_num
    training_args.step_to_drop_video_with_grad = script_args.step_to_drop_video_with_grad
    training_args.use_origin_time = script_args.use_origin_time
    training_args.writing_min_frame = script_args.writing_min_frame
    training_args.writing_max_frame = script_args.writing_max_frame
    training_args.reading_frame = script_args.reading_frame
    training_args.max_block = script_args.max_block
    training_args.enable_stage_yesno_gate = script_args.enable_stage_yesno_gate
    training_args.stage_yesno_suffix_text = script_args.stage_yesno_suffix_text
    training_args.min_candidate_stage = script_args.min_candidate_stage
    training_args.max_candidate_stage = script_args.max_candidate_stage
    training_args.anchor_selection_strategy = script_args.anchor_selection_strategy
    training_args.anchor_min_window = script_args.anchor_min_window
    training_args.anchor_reward_weight = script_args.anchor_reward_weight
    training_args.grounding_loss_weight = script_args.grounding_loss_weight
    training_args.anchor_visible_stage_num = script_args.anchor_visible_stage_num
    training_args.enable_stage_yesno_debug = script_args.enable_stage_yesno_debug
    training_args.keep_anchor_vision_tokens = script_args.keep_anchor_vision_tokens
    training_args.short_moment_only = script_args.short_moment_only
    training_args.out_of_window_penalty_lambda = script_args.out_of_window_penalty_lambda
    # Initialize the GRPO trainer


    # Get reward functions
    if training_args.stage == 1:
        reward_funcs = [reward_funcs_registry_stage1[func] for func in script_args.reward_funcs]
    elif training_args.stage == 2:
        reward_funcs = [reward_funcs_registry_stage2[func] for func in script_args.reward_funcs]
    else:
        raise ValueError(f"Invalid stage: {training_args.stage}")


    #---------------------------------hnx-start: prepare dataset ---------------------------------
    model_config = AutoConfig.from_pretrained(model_args.model_name_or_path)


    # --- 解析 hybrid_per_dataset_max_samples 字符串为字典 ---
    per_dataset_max_samples_dict = {}
    if script_args.hybrid_per_dataset_max_samples:
        for item in script_args.hybrid_per_dataset_max_samples.split(','):
            item = item.strip()
            if ':' in item:
                name, num = item.split(':', 1)
                per_dataset_max_samples_dict[name.strip()] = int(num.strip())

    # --- 解析 hybrid_cache_path，"None" / "" 视为 None ---
    _hybrid_cache_path = script_args.hybrid_cache_path
    if _hybrid_cache_path is not None and _hybrid_cache_path.strip().lower() in ("none", ""):
        _hybrid_cache_path = None

    data_args = SimpleNamespace(
        datasets=script_args.hybrid_datasets,   # 从命令行传入，可逗号分隔多个 dataset key
        max_retries=3,
        per_dataset_max_samples=per_dataset_max_samples_dict, # 从命令行传入，每个子 dataset 的样本上限
        hybrid_cache_path=_hybrid_cache_path,  # 从命令行传入，指定 cache 路径；为 None 则自动生成
        hybrid_downsample_seed=12345,  # 下采样随机种子，保证每次下采样结果一致
    )


    # # 用于做压力测试
    # data_args = SimpleNamespace(
    #     datasets="queryd",   # 这里填你实际注册的 dataset key，可逗号分隔多个
    #     max_retries=3,
    #     per_dataset_max_samples={
    #         'didemo': 8000,      # 20%, 8k (32k)
    #         'coin': 5000,        # 12%, 5k (28k)
    #         'youcook2': 5000,    # 13%, 5k (9k)
    #         'queryd': 5000,      # 12%, 5k (8k)
    #         'hirest_grounding': 3500,   # 10%, 3.5k (4k)
    #         'momentor': 7000,    # 18%, 7k (82k)
    #         'ego4d_naq': 6000    # 15%, 6k (11k)
    #     }, # 每个子 dataset 的样本上限；未配置的子 dataset 不下采样
    #     hybrid_cache_path=None,  # 指定 cache 路径，为 None 则自动生成
    #     hybrid_downsample_seed=12345,  # 下采样随机种子，保证每次下采样结果一致
    # )




    # 多卡训练下 local_rank 参数应设置为当前进程的分布式 local rank（通常通过 torch.distributed.launch or torchrun 启动时由环境变量 LOCAL_RANK 传递）。可如下设置：
    local_rank = int(os.environ.get("LOCAL_RANK", -1))  # 默认为-1用于单卡
    train_dataset = HybridDataset(
        processor=None,
        model_config=model_config,
        model_args=model_args,
        data_args=data_args,
        training_args=training_args
    )

    #---------------------------------hnx-end: prepare dataset ---------------------------------

    trainer = trainer_cls(
        model=model_args.model_name_or_path,
        reward_funcs=reward_funcs,
        args=training_args,
        train_dataset=train_dataset,
        eval_dataset=None,
        peft_config=get_peft_config(model_args),
        attn_implementation=model_args.attn_implementation,
        max_pixels=script_args.max_pixels,
        min_pixels=script_args.min_pixels,
    )
    #---------------------------------hnx-start---------------------------------``
    # 添加 CUDA 内存统计回调
    do_cleanup = os.getenv("CUDA_MEM_CLEANUP", "false").lower() in ("1", "true", "yes", "y", "on")
    trainer.add_callback(CUDAMemCallback(every_steps=100, do_cleanup=do_cleanup, cleanup_every_steps=1))
    #---------------------------------hnx-end---------------------------------``

    if script_args.freeze_vision_model:
        freeze_vision_encoder(trainer.model)
    #---------------------------------hnx-start--------------------------------
    # # Train and push the model to the Hub
    # trainer.train()

    # Check for last checkpoint
    last_checkpoint = None
    if os.path.isdir(training_args.output_dir):
        last_checkpoint = get_last_checkpoint(training_args.output_dir)
    if last_checkpoint is not None and training_args.resume_from_checkpoint is None:
        print(f"Checkpoint detected, resuming training at {last_checkpoint}.")
    
    # Determine checkpoint to resume from
    checkpoint = None
    if training_args.resume_from_checkpoint is not None:
        checkpoint = training_args.resume_from_checkpoint
    elif last_checkpoint is not None:
        checkpoint = last_checkpoint
    
    # Train and push the model to the Hub
    trainer.train(resume_from_checkpoint=checkpoint)
    #---------------------------------hnx-end---------------------------------


    # Save and push to hub
    trainer.save_model(training_args.output_dir)
    # if training_args.push_to_hub:
    #     trainer.push_to_hub(dataset_name=script_args.dataset_name)


if __name__ == "__main__":
    parser = TrlParser((GRPOScriptArguments, GRPOConfig, ModelConfig))
    script_args, training_args, model_args = parser.parse_args_and_config()
    # Migrate legacy wandb config to swanlab.
    if hasattr(training_args, "report_to") and training_args.report_to is not None:
        if isinstance(training_args.report_to, str):
            if training_args.report_to.lower() == "wandb":
                training_args.report_to = "swanlab"
        elif isinstance(training_args.report_to, (list, tuple)):
            normalized = [("swanlab" if str(x).lower() == "wandb" else x) for x in training_args.report_to]
            if isinstance(training_args.report_to, tuple):
                normalized = tuple(normalized)
            training_args.report_to = normalized
    main(script_args, training_args, model_args)
