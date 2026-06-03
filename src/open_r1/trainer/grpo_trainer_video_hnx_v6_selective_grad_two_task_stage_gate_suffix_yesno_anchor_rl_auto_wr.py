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

import math
import os
import textwrap
import time
from collections import defaultdict
from typing import Any, Callable, Optional, Union

import torch
import torch.utils.data
import transformers
from contextlib import nullcontext
from datasets import Dataset, IterableDataset
from packaging import version
from transformers import (
    AutoModelForCausalLM,
    AutoModelForSequenceClassification,
    AutoProcessor,
    AutoTokenizer,
    GenerationConfig,
    PreTrainedModel,
    PreTrainedTokenizerBase,
    Trainer,
    TrainerCallback,
)
from transformers.utils import is_peft_available

try:
    from transformers import Qwen2VLForConditionalGeneration
except ImportError:
    Qwen2VLForConditionalGeneration = None

try:
    from transformers import Qwen2_5_VLForConditionalGeneration
except ImportError:
    Qwen2_5_VLForConditionalGeneration = None

try:
    from transformers import AriaForConditionalGeneration, AriaProcessor
except ImportError:
    AriaForConditionalGeneration = None
    AriaProcessor = None

from trl.data_utils import apply_chat_template, is_conversational, maybe_apply_chat_template
from trl.models import create_reference_model, prepare_deepspeed, unwrap_model_for_generation
from trl.trainer.grpo_config import GRPOConfig
from trl.trainer.utils import generate_model_card, get_comet_experiment_url

import copy
from qwen_vl_utils import process_vision_info

from torch.nn.utils.rnn import pad_sequence
import torch.nn.functional as F
import re
if is_peft_available():
    from peft import PeftConfig, get_peft_model

import json
import random
from my_prompt import MyPrompt
from hnx_code.my_qwen_function_v6 import drop_positions_from_cache_variable_leftpad
from hnx_code.my_qwen_function_v6 import drop_positions_from_cache_variable_leftpad_selective_grad
from hnx_code.my_qwen_function_v6 import _slice_pixel_values_videos_flat_tokens
from hnx_code.my_qwen_function_v6 import _make_stage_video_grid_thw_active
from hnx_code.my_qwen_function_v6 import _qwen25vl_get_rope_index_3d_chunk
from hnx_code.my_qwen_function_v6 import create_keep_mask_drop_between_visionstart_and_visionend 
from hnx_code.my_qwen_function_v6 import create_keep_mask_drop_between_visionstart_and_visionend_for_timestamp
from hnx_code.my_qwen_function_v6 import _build_stage_ranges_by_summaries
from hnx_code.my_qwen_function_v6 import _count_video_tokens_1d
from hnx_code.my_qwen_function_v6 import _build_stage_ranges_by_summaries_for_timestamp

from transformers.cache_utils import DynamicCache

from hnx_code.my_qwen_function_v6_stage_gate_suffix_yesno_anchor_rl import (
    StageSegmentResult,
    SingleSamplePrefillResult,
    _build_body_cache_keep_mask_mask_only as _build_body_cache_keep_mask_mask_only_qwen,
    _build_gated_prefix_visibility_mask as _build_gated_prefix_visibility_mask_qwen,
    _build_gated_prefix_visibility_mask_batch as _build_gated_prefix_visibility_mask_batch_qwen,
    _build_stage_ranges_by_summaries_and_suffix as _build_stage_ranges_by_summaries_and_suffix_qwen,
    _build_system_prompt_position_ids,
    _clone_dynamic_cache_keep_graph,
    _compute_body_positions_single_stage,
    _compute_stage_yesno_logits as _compute_stage_yesno_logits_qwen,
    _decide_stage_keep_mask_for_sample as _decide_stage_keep_mask_for_sample_qwen,
    _dbg_yesno as _dbg_yesno_qwen,
    _extract_system_prompt_len,
    _extract_valid_tokens,
    _forward_system_prompt,
    _get_visual_owner,
    _make_stage_video_grid_single_sample,
    _project_span_through_keep_mask as _project_span_through_keep_mask_qwen,
    _rollout_gate_trace_to_keep_map as _rollout_gate_trace_to_keep_map_qwen,
    _staged_prefill_single_sample,
    _slice_stage_pixel_values_single_sample,
    _stack_stage_yesno_outputs as _stack_stage_yesno_outputs_qwen,
    _truncate_cache_to_len,
    _trim_stage_infos_remove_system_prompt as _trim_stage_infos_remove_system_prompt_qwen,
    _trim_stage_ranges_remove_system_prompt,
    replace_sample_k_stage_parallel,
)


from torch.utils.checkpoint import checkpoint

from transformers import AddedToken
from hnx_code.my_timelabel_function_v6_offset_stage_gate_suffix_yesno import replace_timelabel


# [TBPTT-B ADD] 你下面代码里用到了 List/Dict/Optional 等
from typing import Dict, List, Optional, Tuple

# What we call a reward function is a callable that takes a list of prompts and completions and returns a list of
# rewards. When it's a string, it's a model ID, so it's loaded as a pretrained model.
RewardFunc = Union[str, PreTrainedModel, Callable[[list, list], list[float]]]


class StepPhaseTimingCallback(TrainerCallback):
    """Track per-step wall time so backward+optimizer can be derived."""

    def __init__(self, trainer_ref):
        self.trainer_ref = trainer_ref

    def on_step_begin(self, args, state, control, **kwargs):
        self.trainer_ref._timing_on_step_begin(step=int(getattr(state, "global_step", 0)))

    def on_step_end(self, args, state, control, **kwargs):
        self.trainer_ref._timing_on_step_end(step=int(getattr(state, "global_step", 0)))


SYSTEM_PROMPT = "You are a video analysis expert."


QUESTION_TEMPLATE_STAGE1 = MyPrompt.TEMPLATE_STAGE1
QUESTION_TEMPLATE_STAGE2 = MyPrompt.TEMPLATE_STAGE2
QUESTION_TEMPLATE_STAGE1_PART1 = MyPrompt.TEMPLATE_STAGE1_PART1
QUESTION_TEMPLATE_STAGE1_PART2 = MyPrompt.TEMPLATE_STAGE1_PART2


#---------------------------------------------------------- for TBPTT ----------------------------------------------------------
# =========================
# [TBPTT-B ADD] TBPTT helpers + debug utilities
# =========================

def dynamic_cache_bytes(past: DynamicCache) -> int:
    """Return total bytes of all KV tensors in a DynamicCache."""
    total = 0
    if past is None:
        return 0
    for k, v in zip(getattr(past, "key_cache", []), getattr(past, "value_cache", [])):
        if k is not None:
            total += k.numel() * k.element_size()
        if v is not None:
            total += v.numel() * v.element_size()
    return total


def detach_dynamic_cache_(past: DynamicCache) -> DynamicCache:
    """In-place detach all cache tensors so prefix becomes a constant state."""
    if past is None:
        return past
    for l in range(len(past.key_cache)):
        k = past.key_cache[l]
        v = past.value_cache[l]
        if k is not None:
            past.key_cache[l] = k.detach()
        if v is not None:
            past.value_cache[l] = v.detach()
    # meta fields (版本差异不大，保持即可)
    if hasattr(past, "_seen_tokens"):
        past._seen_tokens = int(past._seen_tokens)
    return past



def detach_dynamic_cache_suffix_(past: DynamicCache, prefix_seq_len: int) -> DynamicCache:
    """
    Only detach the KV cache positions AFTER prefix_seq_len (the newly appended
    suffix from a no_grad forward pass), while keeping the prefix part's gradient
    graph intact.

    This is needed when the prefix KV cache contains summary tokens that must
    retain gradient, but the suffix (vision tokens) was produced under
    torch.no_grad() and should not carry gradient.

    Args:
        past: DynamicCache after a forward pass that appended new KV entries.
        prefix_seq_len: The seq_len of the cache BEFORE the no_grad forward.
            Positions [0, prefix_seq_len) keep gradient;
            positions [prefix_seq_len, ...) are detached.
    """
    if past is None:
        return past
    for l in range(len(past.key_cache)):
        k = past.key_cache[l]  # [bs, kv_heads, total_seq, head_dim]
        v = past.value_cache[l]
        if k is None:
            continue
        total_seq = k.shape[2]
        if prefix_seq_len >= total_seq:
            # nothing new was appended, skip
            continue
        # Split → detach suffix → re-concatenate
        k_prefix = k[:, :, :prefix_seq_len, :]    # keeps grad
        k_suffix = k[:, :, prefix_seq_len:, :]     # detach
        past.key_cache[l] = torch.cat([k_prefix, k_suffix.detach()], dim=2)

        v_prefix = v[:, :, :prefix_seq_len, :]
        v_suffix = v[:, :, prefix_seq_len:, :]
        past.value_cache[l] = torch.cat([v_prefix, v_suffix.detach()], dim=2)
    return past


def shallow_copy_dynamic_cache(past: DynamicCache) -> DynamicCache:
    """
    New DynamicCache object with new list containers but shared tensor storage.
    This prevents in-place list writes in suffix from corrupting the prefix cache.
    """
    new = DynamicCache()
    new.key_cache = list(getattr(past, "key_cache", []))
    new.value_cache = list(getattr(past, "value_cache", []))
    # copy metadata if present (varies by transformers version)
    for attr in ["_seen_tokens"]:
        if hasattr(past, attr):
            setattr(new, attr, getattr(past, attr))
    return new


def cuda_mem_mb() -> Dict[str, float]:
    """Quick CUDA memory snapshot (MB)."""
    if not torch.cuda.is_available():
        return {"alloc": 0.0, "reserved": 0.0, "peak": 0.0}
    alloc = torch.cuda.memory_allocated() / 1024 / 1024
    reserved = torch.cuda.memory_reserved() / 1024 / 1024
    peak = torch.cuda.max_memory_allocated() / 1024 / 1024
    return {"alloc": float(alloc), "reserved": float(reserved), "peak": float(peak)}


def debug_mem_print(tag: str):
    if torch.cuda.is_available():
        m = cuda_mem_mb()
        print(f"[MEM] {tag}: alloc={m['alloc']:.1f}MB reserved={m['reserved']:.1f}MB peak={m['peak']:.1f}MB")
#---------------------------------------------------------- for TBPTT ----------------------------------------------------------






def expand_dynamic_cache_batch(past, target_bs: int):
    # past: DynamicCache
    # 返回独立 storage 的副本，避免 expand view 在后续 forward / selective-grad / ZeRO-3 中别名共享
    out = DynamicCache()
    out.key_cache = []
    out.value_cache = []
    for l in range(len(past.key_cache)):
        k = past.key_cache[l]
        v = past.value_cache[l]
        if k is None:
            out.key_cache.append(None)
            out.value_cache.append(None)
            continue
        bs = k.size(0)
        if bs == target_bs:
            out.key_cache.append(k.clone())
            out.value_cache.append(v.clone())
            continue
        if bs != 1:
            raise ValueError(f"Cache layer {l} has bs={bs}, cannot expand to {target_bs}")
        out.key_cache.append(k.expand(target_bs, -1, -1, -1).clone())
        out.value_cache.append(v.expand(target_bs, -1, -1, -1).clone())
    if hasattr(past, "_seen_tokens"):
        out._seen_tokens = past._seen_tokens
    return out



def drop_positions_from_cache(past_key_values, keep_mask_2d: torch.Tensor):
    bs, seq_len = keep_mask_2d.shape
    k0 = past_key_values.key_cache[0]
    assert bs == k0.shape[0]
    assert seq_len == k0.shape[2]

    # ✅ 要求每个样本保留的位置一致（否则无法保持规则张量形状）
    if not torch.all(keep_mask_2d.eq(keep_mask_2d[0:1])):
        raise ValueError("keep_mask 每个 batch 不一致，无法直接得到规则的 [bs, heads, new_len, dim] cache")

    keep_1d = keep_mask_2d[0].to(torch.bool)  # [seq_len]

    for l in range(len(past_key_values.key_cache)):
        k = past_key_values.key_cache[l]    # [bs, kv_heads, seq_len, head_dim]
        v = past_key_values.value_cache[l]
        past_key_values.key_cache[l] = k[:, :, keep_1d, :].contiguous()
        past_key_values.value_cache[l] = v[:, :, keep_1d, :].contiguous()
    
    return past_key_values


def create_video_token_mask_by_range(input_ids, video_token_start_id, video_token_end_id):
    """
    根据 video token 的 start 和 end id 生成掩码，将 start 和 end 之间的所有 token 标记为需要掩码。
    
    Args:
        input_ids: torch.Tensor, shape (batch_size, seq_len)
        video_token_start_id: int, video token 开始的 id
        video_token_end_id: int, video token 结束的 id
    
    Returns:
        video_token_mask: torch.Tensor (bool), shape (batch_size, seq_len)
                         True 表示不是 video token（保留），False 表示是 video token（掩码）
    """
    
    # 初始化掩码为 True（表示不是 video token）
    video_token_mask = torch.ones_like(input_ids, dtype=torch.bool)
    
    # 获取 start 和 end token 的位置
    video_start_positions = (input_ids == video_token_start_id)
    video_end_positions = (input_ids == video_token_end_id)
    
    # 对于批次中的每个样本
    for batch_idx in range(input_ids.shape[0]):
        start_indices = torch.where(video_start_positions[batch_idx])[0]
        end_indices = torch.where(video_end_positions[batch_idx])[0]
        
        # 确保 start 和 end 数量匹配
        min_pairs = min(len(start_indices), len(end_indices))
        
        # 对于每对 start-end，将它们之间的所有位置（包括 start 和 end）标记为 False
        for i in range(min_pairs):
            start_pos = start_indices[i].item()
            end_pos = end_indices[i].item()
            
            # 确保 end 在 start 之后
            if end_pos > start_pos:
                # 将 start 到 end 之间的所有位置设为 False（表示是 video token）, vision start 和 end 都包含在内
                video_token_mask[batch_idx, start_pos:end_pos+1] = False
    return video_token_mask




def clone_dynamic_cache_keep_graph(past: DynamicCache) -> DynamicCache:
    new = DynamicCache()
    new.key_cache  = [k.clone() for k in past.key_cache]
    new.value_cache = [v.clone() for v in past.value_cache]
    # 其它字段按需拷贝
    return new


def gather_token_logps_no_logsoftmax(logits, targets, chunk_t=64):
    """
    logits:  [B, T, V] (bf16)
    targets: [B, T]
    return:  [B, T]  (same dtype as logits; avoids materializing fp32 [B,t,V] temp)
    """
    B, T, V = logits.shape
    outs = []
    for s in range(0, T, chunk_t):
        lg = logits[:, s:s+chunk_t, :]          # [B, t, V] bf16
        tg = targets[:, s:s+chunk_t]            # [B, t]
        # 关键：不要 lg.float() 物化 [B,t,V] 的 fp32 副本
        denom = torch.logsumexp(lg, dim=-1)   # [B, t]
        num   = torch.gather(lg, -1, tg.unsqueeze(-1)).squeeze(-1)  # [B, t]
        outs.append(num - denom)
        del lg, tg, denom, num
    return torch.cat(outs, dim=1)


def _get_core_model(m):
    # deepspeed engine -> underlying module
    return m.module if hasattr(m, "module") else m


def _diagnose_suffix_logits(
    stage_suffix_full_logits: Optional[list],
    stage_logits: torch.Tensor,
    yes_token_id: int,
    no_token_id: int,
    tokenizer,
    output_path: str,
    step: int,
    stage_gt_labels=None,
):
    """
    Diagnostic function: write suffix last-token logit statistics to a file.
    - Top-10 tokens by probability for each stage's suffix last token
    - Verify yes_token_id / no_token_id correspond to " Yes" / " No"
    - Show yes/no logits and their rank in the distribution
    """
    import os
    lines = []
    lines.append(f"=" * 80)
    lines.append(f"[SUFFIX LOGIT DIAGNOSTIC] step={step}")
    lines.append(f"=" * 80)
    lines.append(f"yes_token_id = {yes_token_id}")
    lines.append(f"no_token_id  = {no_token_id}")

    # Verify token text
    yes_text = tokenizer.decode([yes_token_id])
    no_text = tokenizer.decode([no_token_id])
    lines.append(f"yes_token_id decoded = repr: {repr(yes_text)}")
    lines.append(f"no_token_id  decoded = repr: {repr(no_text)}")
    lines.append("")

    # Also check what " Yes" and " No" encode to
    yes_encode = tokenizer.encode(" Yes", add_special_tokens=False)
    no_encode = tokenizer.encode(" No", add_special_tokens=False)
    lines.append(f"tokenizer.encode(' Yes') = {yes_encode}")
    lines.append(f"tokenizer.encode(' No')  = {no_encode}")
    lines.append(f"Match: yes_token_id in encode(' Yes')? {yes_token_id in yes_encode}")
    lines.append(f"Match: no_token_id  in encode(' No')?  {no_token_id in no_encode}")
    lines.append("")

    # Stage logits summary (the [num_stages, 2] tensor used for anchor RL)
    if stage_logits is not None and stage_logits.size(0) > 0:
        lines.append(f"stage_logits shape = {tuple(stage_logits.shape)}")
        for si in range(stage_logits.size(0)):
            yes_logit = float(stage_logits[si, 0].item())
            no_logit = float(stage_logits[si, 1].item())
            yes_minus_no = yes_logit - no_logit
            gt_label = stage_gt_labels[si] if stage_gt_labels is not None and si < len(stage_gt_labels) else "N/A"
            lines.append(f"  stage[{si}]: yes_logit={yes_logit:.4f}  no_logit={no_logit:.4f}  (yes-no)={yes_minus_no:.4f}  gt_label={gt_label}")
        # Softmax across stages (the anchor selection distribution)
        yes_logits_all = stage_logits[:, 0]
        anchor_probs = torch.softmax(yes_logits_all, dim=0)
        lines.append(f"  anchor_selection_probs (softmax of yes_logits across stages) = {[f'{p:.4f}' for p in anchor_probs.tolist()]}")
        lines.append("")

    # Full logits at suffix last token
    if stage_suffix_full_logits is not None and len(stage_suffix_full_logits) > 0:
        lines.append(f"--- Full vocabulary logits at suffix last token (top-10 per stage) ---")
        for si, full_logits in enumerate(stage_suffix_full_logits):
            lines.append(f"  Stage {si}:")
            probs = torch.softmax(full_logits, dim=0)
            topk_vals, topk_ids = torch.topk(probs, k=10)
            lines.append(f"    Top-10 tokens by probability:")
            for rank, (prob, tid) in enumerate(zip(topk_vals.tolist(), topk_ids.tolist())):
                token_text = tokenizer.decode([tid])
                lines.append(f"      rank={rank}: token_id={tid}  prob={prob:.6f}  text={repr(token_text)}")

            # Where do yes/no rank?
            yes_prob = float(probs[yes_token_id].item())
            no_prob = float(probs[no_token_id].item())
            yes_logit_val = float(full_logits[yes_token_id].item())
            no_logit_val = float(full_logits[no_token_id].item())
            # Compute rank of yes and no
            sorted_probs, sorted_ids = torch.sort(probs, descending=True)
            yes_rank = int((sorted_ids == yes_token_id).nonzero(as_tuple=True)[0].item()) if yes_token_id < probs.numel() else -1
            no_rank = int((sorted_ids == no_token_id).nonzero(as_tuple=True)[0].item()) if no_token_id < probs.numel() else -1
            lines.append(f"    yes_token (id={yes_token_id}, text={repr(yes_text)}): logit={yes_logit_val:.4f} prob={yes_prob:.6f} rank={yes_rank}")
            lines.append(f"    no_token  (id={no_token_id}, text={repr(no_text)}): logit={no_logit_val:.4f} prob={no_prob:.6f} rank={no_rank}")
            lines.append("")
    else:
        lines.append("  [No stage_suffix_full_logits available]")

    lines.append(f"{'=' * 80}\n")

    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    with open(output_path, "a") as f:
        f.write("\n".join(lines) + "\n")



def _build_dummy_pv_for_zero3(
    core_model,
    spatial_merge_size: int,
    device: torch.device,
    dtype: torch.dtype = torch.bfloat16,
) -> Dict[str, torch.Tensor]:
    """Build minimal dummy pixel_values_videos + video_grid_thw so the vision
    encoder forward is always executed, keeping DeepSpeed ZeRO-3 prefetched
    params from remaining INFLIGHT.  The model forward has been patched to
    skip masked_scatter when n_video_tokens == 0, so this is safe."""
    pe = core_model.visual.patch_embed
    in_dim = pe.in_channels * pe.temporal_patch_size * pe.patch_size * pe.patch_size
    merge2 = spatial_merge_size * spatial_merge_size
    dummy_pv = torch.zeros((merge2, in_dim), dtype=dtype, device=device)
    dummy_vg = torch.tensor(
        [[1, spatial_merge_size, spatial_merge_size]], dtype=torch.long, device=device,
    )
    return {"pixel_values_videos": dummy_pv, "video_grid_thw": dummy_vg}


# def _linear_window_schedule_frames(
#     global_step: int,
#     current_epoch: float = 0.0,
#     base_window_frames: int = 60,
#     grow_every_steps: int = 50,
#     grow_ratio: float = 2.0,
# ) -> int:
#     grow_every_steps = int(grow_every_steps)
#     if grow_every_steps > 0:
#         k = max(0, int(global_step)) // grow_every_steps
#     else:
#         k = max(0, int(current_epoch))

#     window = float(base_window_frames) * grow_ratio ** float(k)
#     next_window = float(base_window_frames) * grow_ratio ** float(k+1)
#     sampled = int(random.uniform(window, next_window))
#     return max(1, int(sampled))

def _linear_window_schedule_frames(
    global_step: int,
    current_epoch: float = 0.0,
    base_window_frames: int = 60,
    grow_every_steps: int = 50,
    grow_ratio: float = 2.0,
    window_pool: list = None,
    next_window_pool: list = None,
) -> int:
    grow_every_steps = int(grow_every_steps)
    if grow_every_steps > 0:
        k = max(0, int(global_step)) // grow_every_steps
    else:
        k = max(0, int(current_epoch))

    if window_pool is None:
        window_pool = [72, 72, 144, 288, 576]
    if next_window_pool is None:
        next_window_pool = [72, 144, 288, 576, 1152]

    # clamp k to valid index range
    k = min(k, len(window_pool) - 1)

    window = window_pool[k]
    next_window = next_window_pool[k]
    sampled = int(random.uniform(window, next_window))
    return max(1, int(sampled))




def _sample_window_containing_gt_frames(
    num_frames: int,
    gt_start_idx: int,
    gt_end_idx: int,
    target_window_frames: int,
):
    num_frames = max(1, int(num_frames))
    gt_start_idx = max(0, min(int(gt_start_idx), num_frames - 1))
    gt_end_idx = max(gt_start_idx + 1, min(int(gt_end_idx), num_frames))

    window = min(max(1, int(target_window_frames)), num_frames)
    gt_len = max(1, gt_end_idx - gt_start_idx)

    # If GT itself is longer than the target, expand to fully keep GT.
    if gt_len > window:
        tmp_scale = random.uniform(1.5, 2.0)
        window = min(num_frames, int(gt_len * tmp_scale))

    if window >= num_frames:
        return 0, num_frames

    left_min = max(0, gt_end_idx - window)
    left_max = min(gt_start_idx, num_frames - window)
    if left_max < left_min:
        gt_center = 0.5 * (gt_start_idx + gt_end_idx)
        left = int(max(0, min(round(gt_center - 0.5 * window), num_frames - window)))
    else:
        left = random.randint(int(left_min), int(left_max))

    right = left + window
    return left, right



def _crop_video_tensor_by_frames(
    video_tensor: torch.Tensor,
    start_idx: int,
    end_idx: int,
):
    if not isinstance(video_tensor, torch.Tensor):
        return None, None, None
    if video_tensor.dim() < 1 or video_tensor.size(0) <= 0:
        return None, None, None

    num_frames = int(video_tensor.size(0))
    start_idx = int(max(0, min(num_frames - 1, int(start_idx))))
    end_idx = int(max(start_idx + 1, min(num_frames, int(end_idx))))

    cropped = video_tensor[start_idx:end_idx].clone()
    return cropped, start_idx, end_idx


def _apply_window_curriculum_to_sample(
    sample: dict,
    global_step: int,
    current_epoch: float = 0.0,
    base_window_frames: int = 60,
    grow_every_steps: int = 50,
    grow_ratio: float = 2.0,
    max_window_frames: int = 1200,
    device: torch.device = None,
    use_origin_time: bool = True,
    window_pool: list = None,
    next_window_pool: list = None,
):
    if not isinstance(sample, dict):
        return None

    if "solution" not in sample or "durations" not in sample:
        return None

    try:
        duration = float(sample["durations"])
        sol = sample["solution"]
        # Support multi-span solution (e.g. QVHighlights): use bounding box for window cropping
        if isinstance(sol, list) and len(sol) > 0 and isinstance(sol[0], (list, tuple)):
            # Multi-span: [[s1,e1],[s2,e2],...] -> use bounding box
            gt_start = float(min(s[0] for s in sol))
            gt_end = float(max(s[1] for s in sol))
        else:
            gt_start, gt_end = sol
            gt_start, gt_end = float(gt_start), float(gt_end)
    except Exception:
        return None

    video_inputs = sample.get("video_inputs", None)
    if not isinstance(video_inputs, (list, tuple)) or len(video_inputs) == 0:
        return None
    video_tensor = video_inputs[0]
    if not isinstance(video_tensor, torch.Tensor):
        return None

    video_kwargs = sample.get("video_kwargs", {}) or {}
    fps_val = video_kwargs.get("fps", [2.0])
    if isinstance(fps_val, (list, tuple)):
        fps = float(fps_val[0]) if len(fps_val) > 0 else 2.0
    else:
        fps = float(fps_val)

    target_window_frames = _linear_window_schedule_frames(
        global_step=global_step,
        current_epoch=current_epoch,
        base_window_frames=base_window_frames,
        grow_every_steps=grow_every_steps,
        grow_ratio=grow_ratio,
        window_pool=window_pool,
        next_window_pool=next_window_pool,
    )

    if max_window_frames is not None:
        try:
            max_window_frames = int(max_window_frames)
            if max_window_frames > 0:
                target_window_frames = min(int(target_window_frames), max_window_frames)
        except (TypeError, ValueError):
            pass

    num_frames = int(video_tensor.size(0))
    gt_start_idx = int(max(0, min(num_frames - 1, torch.floor(torch.tensor(gt_start * fps)).item())))
    gt_end_idx = int(max(gt_start_idx + 1, min(num_frames, torch.ceil(torch.tensor(gt_end * fps)).item())))

    win_start_idx, win_end_idx = _sample_window_containing_gt_frames(
        num_frames=num_frames,
        gt_start_idx=gt_start_idx,
        gt_end_idx=gt_end_idx,
        target_window_frames=target_window_frames,
    )
    sampled_window_frame = int(win_end_idx - win_start_idx)
    skip_supervision = (
        int(target_window_frames) > 0 and sampled_window_frame > int(target_window_frames)
    )
    if skip_supervision:
        # If sampled window is too large, force a fixed-length crop so this sample keeps stable compute cost.
        fixed_window = min(num_frames, max(1, int(target_window_frames)))
        gt_center_idx = int(round(0.5 * (gt_start_idx + gt_end_idx)))
        win_start_idx = max(0, min(gt_center_idx - fixed_window // 2, num_frames - fixed_window))
        win_end_idx = win_start_idx + fixed_window

    # No need to crop
    if win_start_idx <= 0 and win_end_idx >= num_frames:
        actual_duration = float(num_frames) / max(fps, 1e-6)
        sample["skip_supervision"] = bool(skip_supervision)
        if use_origin_time:
            sample["time_offset"] = 0.0  # use_origin_time: 无裁剪时 offset 为 0
        return {
            "window_target_frames": float(target_window_frames),
            "window_actual_frames": float(num_frames),
            "window_target_sec": float(target_window_frames / max(fps, 1e-6)),
            "window_actual_sec": float(actual_duration),
            "gt_pos_ratio": float((gt_start + gt_end) * 0.5 / max(duration, 1e-6)),
            "skip_supervision": float(1.0 if skip_supervision else 0.0),
        }

    cropped, real_start_idx, real_end_idx = _crop_video_tensor_by_frames(
        video_tensor=video_tensor,
        start_idx=win_start_idx,
        end_idx=win_end_idx,
    )
    if cropped is None:
        return None

    real_start = float(real_start_idx) / max(fps, 1e-6)
    real_end = float(real_end_idx) / max(fps, 1e-6)
    new_duration = max(1e-6, float(real_end - real_start))

    if use_origin_time:
        # use_origin_time 策略: 保持 GT label 不变，存储 time_offset 用于 processor 生成带偏移的时间戳
        # GT label (sample["solution"]) 保持原始值不变
        # duration 更新为裁剪后的新 duration
        # time_offset = real_start，即裁剪起点在原始视频中的秒数
        time_offset = float(real_start)

        sample["video_inputs"] = [cropped]
        sample["durations"] = float(new_duration)
        # sample["solution"] 保持不变 (原始的 gt_start, gt_end)
        sample["time_offset"] = time_offset
        sample["skip_supervision"] = bool(skip_supervision)

        if isinstance(video_kwargs, dict):
            new_video_kwargs = dict(video_kwargs)
            sample["video_kwargs"] = new_video_kwargs

        gt_center = 0.5 * (gt_start + gt_end)
        gt_pos_ratio = gt_center / max(duration, 1e-6)
    else:
        # 旧策略: 以截取视频开头为时间0点，重映射 GT label
        sol = sample["solution"]
        is_multi_span = isinstance(sol, list) and len(sol) > 0 and isinstance(sol[0], (list, tuple))
        if is_multi_span:
            # Multi-span: remap each segment
            new_spans = []
            for seg in sol:
                ns = max(0.0, min(new_duration, float(seg[0]) - real_start))
                ne = max(0.0, min(new_duration, float(seg[1]) - real_start))
                if ne < ns:
                    ns, ne = ne, ns
                if ne > ns:
                    new_spans.append([ns, ne])
            if not new_spans:
                new_spans = [[0.0, 1e-3]]
            sample["solution"] = new_spans
        else:
            new_gt_start = max(0.0, min(new_duration, gt_start - real_start))
            new_gt_end = max(0.0, min(new_duration, gt_end - real_start))
            if new_gt_end < new_gt_start:
                new_gt_start, new_gt_end = new_gt_end, new_gt_start
            if skip_supervision:
                # Collapse GT to a point; with reward masking below this becomes an effective no-supervision sample.
                gt_point = 0.5 * (new_gt_start + new_gt_end)
                new_gt_start = float(max(0.0, min(new_duration, gt_point)))
                new_gt_end = float(new_gt_start)
            elif new_gt_end <= new_gt_start:
                new_gt_end = min(new_duration, new_gt_start + 1e-3)
            sample["solution"] = (float(new_gt_start), float(new_gt_end))

        sample["video_inputs"] = [cropped]
        sample["durations"] = float(new_duration)
        sample["skip_supervision"] = bool(skip_supervision)

        if isinstance(video_kwargs, dict):
            new_video_kwargs = dict(video_kwargs)
            sample["video_kwargs"] = new_video_kwargs

        gt_center = 0.5 * (new_gt_start + new_gt_end)
        gt_pos_ratio = gt_center / max(new_duration, 1e-6)

    return {
        "window_target_frames": float(target_window_frames),
        "window_actual_frames": float(real_end_idx - real_start_idx),
        "window_target_sec": float(target_window_frames / max(fps, 1e-6)),
        "window_actual_sec": float(new_duration),
        "gt_pos_ratio": float(gt_pos_ratio),
        "skip_supervision": float(1.0 if skip_supervision else 0.0),
    }


def _dist_max_int(x: int, device: torch.device) -> int:
    if torch.distributed.is_available() and torch.distributed.is_initialized():
        t = torch.tensor([int(x)], device=device, dtype=torch.int64)
        torch.distributed.all_reduce(t, op=torch.distributed.ReduceOp.MAX)
        return int(t.item())
    return int(x)


def _dist_max_float(x: float, device: torch.device) -> float:
    """All-reduce MAX for a float value across all distributed ranks."""
    if torch.distributed.is_available() and torch.distributed.is_initialized():
        t = torch.tensor([float(x)], device=device, dtype=torch.float64)
        torch.distributed.all_reduce(t, op=torch.distributed.ReduceOp.MAX)
        return float(t.item())
    return float(x)


class DurationBucketDistributedSampler(torch.utils.data.Sampler):
    """Distributed sampler that keeps durations close across ranks in each step."""

    def __init__(
        self,
        dataset,
        durations,
        *,
        num_replicas: int,
        rank: int,
        batch_size: int,
        shuffle: bool = True,
        seed: int = 0,
        drop_last: bool = False,
        bucket_size_multiplier: int = 50,
    ):
        if num_replicas <= 0:
            raise ValueError(f"num_replicas should be positive, got {num_replicas}")
        if rank < 0 or rank >= num_replicas:
            raise ValueError(f"rank should be in [0, {num_replicas - 1}], got {rank}")
        if len(durations) != len(dataset):
            raise ValueError(
                f"durations length mismatch: len(durations)={len(durations)} vs len(dataset)={len(dataset)}"
            )

        self.dataset = dataset
        self.durations = [float(d) for d in durations]
        self.num_replicas = int(num_replicas)
        self.rank = int(rank)
        self.batch_size = max(1, int(batch_size))
        self.shuffle = bool(shuffle)
        self.seed = int(seed)
        self.drop_last = bool(drop_last)
        self.bucket_size_multiplier = max(1, int(bucket_size_multiplier))
        self.epoch = 0

        dataset_len = len(self.dataset)
        if self.drop_last:
            self.num_samples = dataset_len // self.num_replicas
        else:
            self.num_samples = (dataset_len + self.num_replicas - 1) // self.num_replicas
        self.total_size = self.num_samples * self.num_replicas

    def __len__(self):
        return self.num_samples

    def set_epoch(self, epoch: int):
        self.epoch = int(epoch)

    def __iter__(self):
        dataset_len = len(self.dataset)
        if dataset_len == 0:
            return iter([])

        if self.shuffle:
            g = torch.Generator()
            g.manual_seed(self.seed + self.epoch)
            base_indices = torch.randperm(dataset_len, generator=g).tolist()
        else:
            base_indices = list(range(dataset_len))

        # Sort inside shuffled mega-buckets: keep randomness while reducing duration variance.
        ordered_indices = []
        bucket_span = self.batch_size * self.num_replicas * self.bucket_size_multiplier
        bucket_span = max(self.num_replicas, bucket_span)
        for start in range(0, len(base_indices), bucket_span):
            chunk = base_indices[start : start + bucket_span]
            chunk.sort(key=lambda i: self.durations[i])
            ordered_indices.extend(chunk)

        if not self.drop_last:
            if len(ordered_indices) < self.total_size:
                pad = self.total_size - len(ordered_indices)
                ordered_indices.extend(ordered_indices[:pad])
            else:
                ordered_indices = ordered_indices[: self.total_size]
        else:
            ordered_indices = ordered_indices[: self.total_size]

        # Same strided partitioning as DistributedSampler, but on duration-grouped order.
        rank_indices = ordered_indices[self.rank : self.total_size : self.num_replicas]
        return iter(rank_indices)


DEBUG_PREFIX = "[K-STAGE-TRAINER]"



def _dbg(msg: str) -> None:
    return None



def _dist_rank() -> int:
    if torch.distributed.is_available() and torch.distributed.is_initialized():
        return int(torch.distributed.get_rank())
    return -1



def _dbg_yesno_diag(enabled: bool, msg: str) -> None:
    if enabled:
        print(f"[YESNO-DIAG][rank{_dist_rank()}] {msg}")



def _canonicalize_rollout_gate_trace(trace: Dict[str, Any]) -> Dict[str, Any]:
    stage_indices = [int(x) for x in trace.get("stage_indices", [])]
    stage_keep_mask = [bool(x) for x in trace.get("stage_keep_mask", [])]
    raw_stage_actions = trace.get("stage_actions", None)
    if isinstance(raw_stage_actions, list):
        stage_actions = [0 if int(x) <= 0 else 1 for x in raw_stage_actions]
    else:
        stage_actions = [0 if keep else 1 for keep in stage_keep_mask]
    if len(stage_indices) != len(stage_keep_mask) or len(stage_indices) != len(stage_actions):
        raise ValueError(
            f"Invalid rollout gate trace: stage_indices={len(stage_indices)} keep_mask={len(stage_keep_mask)} actions={len(stage_actions)}"
        )
    return {
        "stage_indices": stage_indices,
        "stage_keep_mask": stage_keep_mask,
        "stage_actions": stage_actions,
        "anchor_stage_idx": int(trace.get("anchor_stage_idx", -1)),
        "visible_stage_indices": [int(x) for x in trace.get("visible_stage_indices", [])],
        "fallback_used": bool(trace.get("fallback_used", False)),
    }



def _normalize_rollout_gate_traces(
    rollout_gate_traces: Any,
    expected_count: int,
) -> Optional[List[Dict[str, List[Union[int, bool]]]]]:
    if rollout_gate_traces is None:
        return None
    if isinstance(rollout_gate_traces, dict):
        traces = [rollout_gate_traces]
    elif isinstance(rollout_gate_traces, list):
        traces = list(rollout_gate_traces)
    else:
        raise ValueError(f"Unsupported rollout gate trace type: {type(rollout_gate_traces)}")
    if len(traces) == 0:
        return None
    if expected_count > 0 and len(traces) not in (1, expected_count):
        raise ValueError(
            f"Unexpected rollout gate trace count: got {len(traces)}, expected 1 or {expected_count}"
        )
    canonical = [_canonicalize_rollout_gate_trace(trace) for trace in traces]
    if expected_count > 0 and len(canonical) == 1 and expected_count > 1:
        canonical = canonical * expected_count
    return canonical



def _build_stage_action_tensors_from_rollout_traces(
    rollout_gate_traces: Optional[List[Dict[str, List[Union[int, bool]]]]],
    stage_indices: Optional[torch.Tensor],
    expected_rollout_count: int,
    device: torch.device,
) -> Tuple[torch.Tensor, torch.Tensor]:
    rollout_count = max(0, int(expected_rollout_count))
    stage_indices_t = (
        stage_indices.to(device=device, dtype=torch.long)
        if isinstance(stage_indices, torch.Tensor)
        else torch.empty((0,), dtype=torch.long, device=device)
    )
    stage_count = int(stage_indices_t.numel())
    action_ids = torch.zeros((rollout_count, stage_count), dtype=torch.long, device=device)
    valid_mask = torch.zeros((rollout_count, stage_count), dtype=torch.bool, device=device)
    if rollout_gate_traces is None or rollout_count == 0 or stage_count == 0:
        return action_ids, valid_mask

    if len(rollout_gate_traces) == 1 and rollout_count > 1:
        traces = rollout_gate_traces * rollout_count
    elif len(rollout_gate_traces) == rollout_count:
        traces = rollout_gate_traces
    else:
        raise ValueError(
            f"Unexpected rollout trace count for gate actions: got {len(rollout_gate_traces)}, expected {rollout_count}"
        )

    base_stage_indices = [int(x) for x in stage_indices_t.view(-1).tolist()]
    for row_idx, trace in enumerate(traces):
        trace_stage_indices = [int(x) for x in trace.get("stage_indices", [])]
        trace_keep_mask = [bool(x) for x in trace.get("stage_keep_mask", [])]
        raw_stage_actions = trace.get("stage_actions", None)
        if isinstance(raw_stage_actions, list):
            trace_stage_actions = [0 if int(x) <= 0 else 1 for x in raw_stage_actions]
        else:
            trace_stage_actions = [0 if keep else 1 for keep in trace_keep_mask]
        if len(trace_stage_indices) != len(trace_keep_mask) or len(trace_stage_indices) != len(trace_stage_actions):
            raise ValueError(
                f"Invalid rollout action trace lengths: stage_indices={len(trace_stage_indices)} keep_mask={len(trace_keep_mask)} actions={len(trace_stage_actions)}"
            )
        action_map = {int(stage_idx): int(action) for stage_idx, action in zip(trace_stage_indices, trace_stage_actions)}
        for col_idx, stage_idx in enumerate(base_stage_indices):
            if stage_idx in action_map:
                action_ids[row_idx, col_idx] = int(action_map[stage_idx])
                valid_mask[row_idx, col_idx] = True
    return action_ids, valid_mask



def _compute_stage_sr_hits_from_rollout_traces(
    rollout_gate_traces: Optional[List[Dict[str, List[Union[int, bool]]]]],
    stage_gt_labels: Optional[Union[List[int], torch.Tensor]],
    expected_rollout_count: int,
    device: torch.device,
) -> torch.Tensor:
    rollout_count = max(0, int(expected_rollout_count))
    hits = torch.zeros((rollout_count,), dtype=torch.float32, device=device)
    if rollout_gate_traces is None or rollout_count == 0:
        return hits
    if isinstance(stage_gt_labels, torch.Tensor):
        stage_gt_labels_list = [float(x) for x in stage_gt_labels.view(-1).tolist()]
    elif isinstance(stage_gt_labels, list):
        stage_gt_labels_list = [float(x) for x in stage_gt_labels]
    else:
        stage_gt_labels_list = []
    if len(stage_gt_labels_list) == 0:
        return hits
    if len(rollout_gate_traces) == 1 and rollout_count > 1:
        traces = rollout_gate_traces * rollout_count
    elif len(rollout_gate_traces) == rollout_count:
        traces = rollout_gate_traces
    else:
        raise ValueError(
            f"Unexpected rollout trace count for SR hits: got {len(rollout_gate_traces)}, expected {rollout_count}"
        )
    positive_stage_set = {idx for idx, label in enumerate(stage_gt_labels_list) if float(label) > 0.0}
    if len(positive_stage_set) == 0:
        return hits
    for row_idx, trace in enumerate(traces):
        keep_map = _rollout_gate_trace_to_keep_map_qwen(trace)
        if keep_map is None:
            continue
        hit = any(bool(keep_map.get(int(stage_idx), False)) for stage_idx in positive_stage_set)
        hits[row_idx] = 1.0 if hit else 0.0
    return hits


def _build_stage_overlap_distribution(
    stage_gt_labels: Optional[Union[List[float], torch.Tensor]],
    device: torch.device,
) -> torch.Tensor:
    if isinstance(stage_gt_labels, torch.Tensor):
        vals = stage_gt_labels.to(device=device, dtype=torch.float32).view(-1)
    elif isinstance(stage_gt_labels, list):
        vals = torch.tensor([float(x) for x in stage_gt_labels], dtype=torch.float32, device=device)
    else:
        return torch.empty((0,), dtype=torch.float32, device=device)
    if vals.numel() == 0:
        return vals
    vals = torch.where(vals > 0.0, vals, torch.zeros_like(vals))
    total = vals.sum()
    if total > 0.0:
        vals = vals / total
    return vals


def _stage_window_from_anchor(anchor_stage_idx: int, stage_count: int, window_size: int) -> List[int]:
    if stage_count <= 0:
        return []
    width = max(1, min(int(window_size), int(stage_count)))
    anchor = max(0, min(int(anchor_stage_idx), int(stage_count) - 1))
    start = max(0, min(anchor - (width // 2), stage_count - width))
    end = start + width
    return list(range(start, end))


def _build_anchor_rewards_and_visibility(
    rollout_gate_traces: Optional[List[Dict[str, Any]]],
    stage_gt_labels: Optional[Union[List[float], torch.Tensor]],
    expected_rollout_count: int,
    anchor_visible_stage_num: int,
    device: torch.device,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    rollout_count = max(0, int(expected_rollout_count))
    anchor_rewards = torch.zeros((rollout_count,), dtype=torch.float32, device=device)
    visible_has_gt = torch.zeros((rollout_count,), dtype=torch.bool, device=device)
    anchor_indices = torch.full((rollout_count,), -1, dtype=torch.long, device=device)
    stage_dist = _build_stage_overlap_distribution(stage_gt_labels, device=device)
    stage_count = int(stage_dist.numel())
    if rollout_gate_traces is None or rollout_count == 0 or stage_count == 0:
        return anchor_rewards, visible_has_gt, anchor_indices
    if len(rollout_gate_traces) == 1 and rollout_count > 1:
        traces = rollout_gate_traces * rollout_count
    elif len(rollout_gate_traces) == rollout_count:
        traces = rollout_gate_traces
    else:
        raise ValueError(
            f"Unexpected rollout trace count for anchor rewards: got {len(rollout_gate_traces)}, expected {rollout_count}"
        )
    for row_idx, trace in enumerate(traces):
        anchor_idx = int(trace.get("anchor_stage_idx", -1))
        anchor_indices[row_idx] = anchor_idx
        if 0 <= anchor_idx < stage_count:
            anchor_rewards[row_idx] = float(stage_dist[anchor_idx].item())
        visible_stage_indices = [int(x) for x in trace.get("visible_stage_indices", [])]
        if len(visible_stage_indices) == 0 and 0 <= anchor_idx < stage_count:
            visible_stage_indices = _stage_window_from_anchor(anchor_idx, stage_count, window_size=anchor_visible_stage_num)
        visible_has_gt[row_idx] = any(0 <= idx < stage_count and float(stage_dist[idx].item()) > 0.0 for idx in visible_stage_indices)
    return anchor_rewards, visible_has_gt, anchor_indices


def _compute_visible_window_time_range(
    rollout_gate_traces: Optional[List[Dict[str, Any]]],
    stage_time_infos: List[Dict[str, Any]],
    expected_rollout_count: int,
) -> List[Optional[Tuple[float, float]]]:
    """Compute the visible time window W=[ws, we] for each rollout.

    For each rollout, union the time_range of all visible stages to get
    the overall visible window.

    Returns:
        List of (ws, we) tuples, one per rollout. None if no visible stages.
    """
    rollout_count = max(0, int(expected_rollout_count))
    if rollout_gate_traces is None or rollout_count == 0 or len(stage_time_infos) == 0:
        return [None] * rollout_count

    if len(rollout_gate_traces) == 1 and rollout_count > 1:
        traces = rollout_gate_traces * rollout_count
    elif len(rollout_gate_traces) == rollout_count:
        traces = rollout_gate_traces
    else:
        return [None] * rollout_count

    # Build stage_idx -> time_range mapping
    stage_time_map: Dict[int, Tuple[float, float]] = {}
    for info in stage_time_infos:
        idx = int(info.get("stage_idx", -1))
        tr = info.get("time_range")
        if idx >= 0 and tr is not None:
            stage_time_map[idx] = (float(tr[0]), float(tr[1]))

    result: List[Optional[Tuple[float, float]]] = []
    for trace in traces:
        visible_indices = [int(x) for x in trace.get("visible_stage_indices", [])]
        if len(visible_indices) == 0:
            result.append(None)
            continue
        ws = float('inf')
        we = float('-inf')
        for idx in visible_indices:
            if idx in stage_time_map:
                s, e = stage_time_map[idx]
                ws = min(ws, s)
                we = max(we, e)
        if ws < we:
            result.append((ws, we))
        else:
            result.append(None)
    return result


def _compute_out_of_window_penalty(
    completion_texts: List[str],
    visible_windows: List[Optional[Tuple[float, float]]],
    lambda_out: float,
    device: torch.device,
) -> torch.Tensor:
    """Compute per-sample penalty factor for predictions extending beyond visible window.

    penalty_factor = 1 - lambda_out * P_out
    where P_out = 1 - |P ∩ W| / (|P| + eps)

    Returns:
        Tensor of shape (B,) with values in [1 - lambda_out, 1.0].
    """
    B = len(completion_texts)
    factors = torch.ones((B,), dtype=torch.float32, device=device)
    if lambda_out <= 0.0 or len(visible_windows) == 0:
        return factors

    eps = 1e-6
    for i, (text, window) in enumerate(zip(completion_texts, visible_windows)):
        if window is None:
            continue
        ws, we = window
        # Parse prediction from completion text
        answer_matches = re.findall(r"<answer>(.*?)</answer>", text, re.DOTALL)
        if not answer_matches:
            continue
        last_answer = answer_matches[-1]
        matches = re.findall(r"(\d+\.?\d*) (to|and) (\d+\.?\d*)", last_answer, re.IGNORECASE)
        if not matches:
            continue
        ps = float(matches[-1][0])
        pe = float(matches[-1][2])
        p_len = pe - ps
        if p_len <= 0:
            continue
        # Compute intersection length
        inter = max(0.0, min(pe, we) - max(ps, ws))
        p_out = 1.0 - inter / (p_len + eps)
        factors[i] = 1.0 - lambda_out * p_out
    return factors


def _stage_mode_from_sets(grad_stage_set: Optional[set], summary_grad_stage_set: Optional[set]) -> str:
    grad_stage_set = grad_stage_set or set()
    summary_grad_stage_set = summary_grad_stage_set or set()
    if len(grad_stage_set) > 0:
        return "writing"
    if len(summary_grad_stage_set) > 0:
        return "reading"
    return "reading"



def _expand_dynamic_cache_batch_local(past: Optional[DynamicCache], target_bs: int) -> DynamicCache:
    new = DynamicCache()
    if past is None:
        return new
    new.key_cache = []
    new.value_cache = []
    for k, v in zip(getattr(past, "key_cache", []), getattr(past, "value_cache", [])):
        if k is None:
            new.key_cache.append(None)
            new.value_cache.append(None)
            continue
        bs = int(k.size(0))
        if bs == target_bs:
            new.key_cache.append(k.clone())
            new.value_cache.append(v.clone())
        elif bs == 1:
            new.key_cache.append(k.expand(target_bs, -1, -1, -1))
            new.value_cache.append(v.expand(target_bs, -1, -1, -1))
        else:
            raise ValueError(f"Cannot expand cache batch from bs={bs} to {target_bs}")
    if hasattr(past, "_seen_tokens"):
        new._seen_tokens = getattr(past, "_seen_tokens")
    return new


def _build_summary_insert_ids(num_segments: int, summary_num: int) -> List[int]:
    if summary_num is None or summary_num <= 0 or num_segments <= 0:
        return []
    cur_summary_num = min(int(summary_num), int(num_segments))
    if cur_summary_num <= 0:
        return []
    summary_interval = max(1, int(num_segments) // cur_summary_num)
    insert_ids = [max(0, int(num_segments) - 1 - j * summary_interval) for j in range(cur_summary_num)]
    return list(sorted(insert_ids))


def _build_stage_time_infos(num_segments: int, summary_num: int, second_per_grid_t: float, time_offset: float = 0.0) -> List[Dict[str, Any]]:
    insert_ids = _build_summary_insert_ids(num_segments, summary_num)
    infos: List[Dict[str, Any]] = []
    for block_id in range(len(insert_ids) + 1):
        if len(insert_ids) == 0:
            frame_start = 0
            frame_end = num_segments
        elif block_id == 0:
            frame_start = 0
            frame_end = insert_ids[0] + 1
        elif block_id == len(insert_ids):
            frame_start = insert_ids[-1] + 1
            frame_end = num_segments
        else:
            frame_start = insert_ids[block_id - 1] + 1
            frame_end = insert_ids[block_id] + 1
        infos.append(
            {
                "stage_idx": block_id,
                "gate_enabled": block_id < len(insert_ids),
                "time_range": (float(time_offset + frame_start * second_per_grid_t), float(time_offset + frame_end * second_per_grid_t)),
            }
        )
    return infos


def _normalize_gt_spans(solution: Any) -> List[Tuple[float, float]]:
    if isinstance(solution, list) and len(solution) > 0 and isinstance(solution[0], (list, tuple)):
        return [(float(seg[0]), float(seg[1])) for seg in solution]
    if isinstance(solution, (list, tuple)) and len(solution) >= 2:
        return [(float(solution[0]), float(solution[1]))]
    return []


def _compute_overlap_length(stage_range: Tuple[float, float], gt_spans: List[Tuple[float, float]]) -> float:
    stage_start, stage_end = stage_range
    overlap = 0.0
    for gt_start, gt_end in gt_spans:
        overlap += max(0.0, min(stage_end, gt_end) - max(stage_start, gt_start))
    return overlap


def _build_stage_gt_labels(
    video_grid_thw: Optional[torch.Tensor],
    second_per_grid_ts: Optional[torch.Tensor],
    summary_num: int,
    solution: Any,
    time_offset: float = 0.0,
) -> List[float]:
    if not isinstance(video_grid_thw, torch.Tensor) or video_grid_thw.numel() == 0:
        return []
    num_segments = int(video_grid_thw[0, 0].item())
    if isinstance(second_per_grid_ts, torch.Tensor) and second_per_grid_ts.numel() > 0:
        second_per_grid_t = float(second_per_grid_ts.view(-1)[0].item())
    else:
        second_per_grid_t = 1.0
    stage_infos = _build_stage_time_infos(num_segments, summary_num, second_per_grid_t, time_offset=time_offset)
    gt_spans = _normalize_gt_spans(solution)
    labels: List[float] = []
    if len(gt_spans) == 0:
        for stage_info in stage_infos:
            labels.append(-100.0 if not stage_info["gate_enabled"] else 0.0)
        return labels

    gated_overlaps: List[float] = []
    for stage_info in stage_infos:
        if not stage_info["gate_enabled"]:
            labels.append(-100.0)
            continue
        overlap = _compute_overlap_length(stage_info["time_range"], gt_spans)
        gated_overlaps.append(overlap)
        labels.append(overlap)

    total_overlap = sum(gated_overlaps)
    if total_overlap > 0.0:
        labels = [(-100.0 if x < 0.0 else float(x / total_overlap)) for x in labels]
    else:
        labels = [(-100.0 if x < 0.0 else 0.0) for x in labels]
    return labels



def _leftpad_tokens_positions(
    token_rows: List[torch.Tensor],
    pos_rows: List[torch.Tensor],
    pad_token_id: int,
    device: torch.device,
    force_one_valid_for_empty: bool = False,
):
    max_len = max((int(t.numel()) for t in token_rows), default=0)
    if max_len == 0:
        if not force_one_valid_for_empty:
            return None, None, None, []
        max_len = 1

    bs = len(token_rows)
    input_ids = torch.full((bs, max_len), pad_token_id, dtype=torch.long, device=device)
    attn = torch.zeros((bs, max_len), dtype=torch.long, device=device)
    pos = torch.ones((3, bs, max_len), dtype=torch.long, device=device)
    lengths: List[int] = []

    for row_idx in range(bs):
        tokens = token_rows[row_idx]
        poss = pos_rows[row_idx]
        cur_len = int(tokens.numel())
        lengths.append(cur_len)
        if cur_len > 0:
            start = max_len - cur_len
            input_ids[row_idx, start:] = tokens
            attn[row_idx, start:] = 1
            pos[:, row_idx, start:] = poss
        elif force_one_valid_for_empty:
            attn[row_idx, -1] = 1
    return input_ids, attn, pos, lengths



def _build_body_keep_mask(
    body_ids: torch.Tensor,
    body_len: int,
    stage_has_vision: bool,
    split_pos: int,
    vision_start_local: Optional[int],
    vision_start_id: int,
    summary_token_ids: Optional[torch.Tensor],
    drop_the_summary_token: bool,
    summary_span_local: Optional[Tuple[int, int]] = None,
    suffix_span_local: Optional[Tuple[int, int]] = None,
    keep_summary: Optional[bool] = None,
) -> torch.Tensor:
    keep = _build_body_cache_keep_mask_mask_only_qwen(
        body_ids=body_ids,
        vision_start_id=vision_start_id,
        summary_token_ids=summary_token_ids,
    )
    if body_len == 0 or not stage_has_vision:
        return keep
    if vision_start_local is not None and split_pos > vision_start_local:
        keep = keep.clone()
        keep[vision_start_local:split_pos] = False
    return keep



def _staged_prefill_single_sample_reading(
    *,
    model,
    full_input_ids_1: torch.Tensor,
    full_attention_mask_1: torch.Tensor,
    pad_token_id: int,
    video_token_id: int,
    vision_start_id: int,
    vision_end_id: int,
    summary_token_ids: Optional[torch.Tensor],
    drop_the_summary_token: bool,
    spatial_merge_size: int,
    pixel_values_videos: Optional[torch.Tensor],
    video_grid_thw: Optional[torch.Tensor],
    second_per_grid_ts: Optional[torch.Tensor],
    suffix_token_ids: Optional[Union[List[int], torch.Tensor]] = None,
    enable_stage_yesno_gate: bool = False,
    yes_token_id: Optional[int] = None,
    no_token_id: Optional[int] = None,
    stage_gt_labels: Optional[Union[List[int], torch.Tensor]] = None,
    enable_stage_gate_sampling: bool = False,
    stage_gate_sample_temperature: float = 1.0,
    min_candidate_stage: int = 1,
    max_candidate_stage: int = 1,
    enable_stage_yesno_debug: bool = False,
    debug_context: str = "",
    forced_stage_keep_map: Optional[Dict[int, bool]] = None,
    keep_anchor_vision_tokens: bool = False,
    short_moment_only: bool = False,
) -> SingleSamplePrefillResult:
    device = full_input_ids_1.device
    valid_input_ids = _extract_valid_tokens(full_input_ids_1[0], full_attention_mask_1[0])
    diag_prefix = f"{debug_context} " if debug_context else ""
    _dbg(f"reading prefill start: valid_len={valid_input_ids.numel()}")

    if enable_stage_yesno_gate and summary_token_ids is not None and suffix_token_ids is not None:
        stage_ranges_1, stage_infos_1 = _build_stage_ranges_by_summaries_and_suffix_qwen(
            full_input_ids_1,
            full_attention_mask_1,
            summary_token_ids,
            suffix_token_ids,
            enable_stage_yesno_debug=enable_stage_yesno_debug,
        )
    elif summary_token_ids is None:
        stage_ranges, _, _, _ = _build_stage_ranges_by_summaries_for_timestamp(full_input_ids_1, full_attention_mask_1)
        stage_ranges_1 = list(stage_ranges[0])
        stage_infos_1 = [{"gate_enabled": False, "summary_span": None, "suffix_span": None} for _ in stage_ranges_1]
    else:
        stage_ranges, _, _, _ = _build_stage_ranges_by_summaries(full_input_ids_1, full_attention_mask_1, summary_token_ids)
        stage_ranges_1 = list(stage_ranges[0])
        stage_infos_1 = [{"gate_enabled": False, "summary_span": None, "suffix_span": None} for _ in stage_ranges_1]
    _dbg(f"reading raw stage ranges={stage_ranges_1}")

    # system_prompt_len 仅用于 debug 日志
    system_prompt_len = _extract_system_prompt_len(valid_input_ids, vision_start_id)
    _dbg(f"reading system_prompt_len={system_prompt_len}")

    # stage_ranges_1 从 0 开始，包含 system prompt，第一个 stage 自然包含 system prompt tokens。

    # NOTE: 不再 trim system prompt、不再单独 forward system prompt。
    # stage_ranges_1 从 0 开始，包含 system prompt，第一个 stage 自然包含 system prompt tokens。

    if isinstance(stage_gt_labels, torch.Tensor):
        stage_gt_labels_list: Optional[List[float]] = [float(x) for x in stage_gt_labels.view(-1).tolist()]
    elif isinstance(stage_gt_labels, list):
        stage_gt_labels_list = [float(x) for x in stage_gt_labels]
    else:
        stage_gt_labels_list = None

    video_token_ids = torch.tensor([video_token_id], dtype=torch.long, device=device)
    stage_video_counts: List[int] = []
    for stage_idx, (s, e) in enumerate(stage_ranges_1):
        stage_count = _count_video_tokens_1d(valid_input_ids[s:e], video_token_ids)
        stage_video_counts.append(stage_count)
        _dbg(f"reading stage {stage_idx}: range=({s},{e}) body_len={e - s} video_tokens={stage_count}")

    max_pos_so_far = -1

    stage_video_offsets: List[int] = []
    consumed_video = 0
    for count in stage_video_counts:
        stage_video_offsets.append(consumed_video)
        consumed_video += int(count)
    _dbg(f"reading stage_video_offsets={stage_video_offsets} total_video_tokens={consumed_video}")

    tail_stage_meta: Optional[Dict[str, Any]] = None
    parallel_stage_indices: List[int] = []
    for stage_idx, ((s, e), stage_info, stage_video_count) in enumerate(zip(stage_ranges_1, stage_infos_1, stage_video_counts)):
        if int(stage_video_count) > 0:
            parallel_stage_indices.append(stage_idx)
            continue
        if stage_idx == len(stage_ranges_1) - 1:
            tail_stage_meta = {
                "stage_idx": stage_idx,
                "range": (s, e),
                "stage_info": stage_info,
                "gate_label": None if stage_gt_labels_list is None or stage_idx >= len(stage_gt_labels_list) else float(stage_gt_labels_list[stage_idx]),
            }
            _dbg_yesno_qwen(enable_stage_yesno_debug, f"reading defer final text-only stage={stage_idx} range=({s},{e})")
        else:
            raise ValueError(
                f"Mask-only reading variant expects only the final stage to be text-only, but stage {stage_idx} has no video tokens."
            )

    _dbg_yesno_diag(
        enable_stage_yesno_debug,
        f"{diag_prefix}reading-control system_prompt_len={system_prompt_len} body_stage_count={len(stage_ranges_1)} stage_video_counts={stage_video_counts} parallel_stage_indices={parallel_stage_indices} tail_stage_idx={None if tail_stage_meta is None else int(tail_stage_meta['stage_idx'])} tail_range={None if tail_stage_meta is None else tail_stage_meta['range']} stage_gt_labels={stage_gt_labels_list}",
    )

    stage_segments: List[StageSegmentResult] = []
    stage_yesno_logits_list: List[torch.Tensor] = []
    stage_yesno_labels_list: List[float] = []
    stage_yesno_stage_indices_list: List[int] = []
    stage_yesno_keep_list: List[bool] = []
    stage_yesno_action_list: List[int] = []

    # Accumulated cache: 空 cache，system prompt 包含在第一个 stage 中
    accumulated_cache = DynamicCache()
    accumulated_seq_len = 0
    last_stage_logits: Optional[torch.Tensor] = None  # 最后一个 stage 的 logits（用于 no-tail fallback）

    # Rolling best anchor vision KV tracking
    best_vision_kv: Optional[List[Tuple[torch.Tensor, torch.Tensor]]] = None
    best_vision_ids: Optional[torch.Tensor] = None
    best_vision_len: int = 0
    best_vision_diff: float = float('-inf')
    best_vision_stage_idx: int = -1
    stage_diffs: Dict[int, float] = {}

    for stage_idx in parallel_stage_indices:
        s, e = stage_ranges_1[stage_idx]
        stage_info = stage_infos_1[stage_idx] if stage_idx < len(stage_infos_1) else {"gate_enabled": False, "summary_span": None, "suffix_span": None}
        body_ids = valid_input_ids[s:e]
        body_len = int(body_ids.numel())
        stage_video_count = int(stage_video_counts[stage_idx])
        stage_video_offset = int(stage_video_offsets[stage_idx])
        stage_vg = _make_stage_video_grid_single_sample(stage_video_count, video_grid_thw, spatial_merge_size)
        if stage_video_count > 0 and stage_vg is None:
            raise ValueError(
                f"reading stage {stage_idx} cannot build stage video_grid_thw for stage_video_count={stage_video_count}"
            )
        stage_spg = second_per_grid_ts[0:1].to(device) if isinstance(second_per_grid_ts, torch.Tensor) and second_per_grid_ts.numel() > 0 else None
        body_pos, stage_max_pos = _compute_body_positions_single_stage(
            body_ids=body_ids,
            stage_video_count=stage_video_count,
            base_offset=max_pos_so_far + 1,
            video_grid_thw_single=video_grid_thw,
            second_per_grid_ts_single=stage_spg,
            video_token_id=video_token_id,
            spatial_merge_size=spatial_merge_size,
        )
        if body_len > 0:
            max_pos_so_far = max(max_pos_so_far, stage_max_pos)

        ve_positions = (body_ids == vision_end_id).nonzero(as_tuple=False).squeeze(-1)
        vs_positions = (body_ids == vision_start_id).nonzero(as_tuple=False).squeeze(-1)
        split_pos = int(ve_positions[-1].item()) + 1 if ve_positions.numel() > 0 else body_len
        vision_len = min(split_pos, body_len)
        summary_len = max(0, body_len - vision_len)
        summary_span = stage_info.get("summary_span")
        suffix_span = stage_info.get("suffix_span")
        summary_span_local = None if summary_span is None else (int(summary_span[0] - s), int(summary_span[1] - s))
        suffix_span_local = None if suffix_span is None else (int(suffix_span[0] - s), int(suffix_span[1] - s))

        vision_ids = body_ids[:vision_len]
        summary_ids = body_ids[vision_len:]
        vision_pos = body_pos[:, :vision_len]
        summary_pos = body_pos[:, vision_len:]
        gate_label = None if stage_gt_labels_list is None or stage_idx >= len(stage_gt_labels_list) else float(stage_gt_labels_list[stage_idx])

        _dbg(
            f"reading stage {stage_idx}: body_len={body_len} vision_len={vision_len} summary_len={summary_len} "
            f"pos_start={(int(body_pos[0, 0].item()) if body_pos.numel() > 0 else 'NA')} "
            f"pos_end={(int(body_pos[0, -1].item()) if body_pos.numel() > 0 else 'NA')}"
        )
        _dbg_yesno_qwen(
            enable_stage_yesno_debug,
            f"reading stage={stage_idx} gate_enabled={bool(stage_info.get('gate_enabled', False))} summary_local={summary_span_local} suffix_local={suffix_span_local} gate_label={gate_label if gate_label is None else f'{gate_label:.6f}'}",
        )

        if body_len == 0:
            continue

        # --- Vision forward (no_grad) ---
        stage_mm_kwargs_vision: Dict[str, torch.Tensor] = {}
        stage_pv = _slice_stage_pixel_values_single_sample(
            pixel_values_videos=pixel_values_videos,
            start_video_token_idx=stage_video_offset,
            stage_video_count=stage_video_count,
            spatial_merge_size=spatial_merge_size,
        )
        if stage_pv is not None:
            stage_mm_kwargs_vision["pixel_values_videos"] = stage_pv.to(device)
            stage_mm_kwargs_vision["video_grid_thw"] = stage_vg[0:1].to(device)
            if isinstance(second_per_grid_ts, torch.Tensor) and second_per_grid_ts.numel() > 0:
                stage_mm_kwargs_vision["second_per_grid_ts"] = second_per_grid_ts[0:1].to(device)
            _dbg(
                f"reading stage {stage_idx} vision mm kwargs: pv_shape={tuple(stage_mm_kwargs_vision['pixel_values_videos'].shape)} "
                f"vg_shape={tuple(stage_mm_kwargs_vision['video_grid_thw'].shape)}"
            )
        else:
            stage_mm_kwargs_vision.update(_build_dummy_pv_for_zero3(_get_core_model(model), spatial_merge_size, device))
            _dbg(f"reading stage {stage_idx} vision pass uses dummy pv")

        # 直接使用 accumulated_cache（不 clone），与 two_task.py 和 writing 模式保持一致。
        # clone 不是必须的：vision forward 原地更新 cache，summary forward 继续原地更新。
        # prefix_kv_refs 从 accumulated_cache 取，保留梯度链。
        stage_cache = accumulated_cache

        # Capture prefix_kv_refs from the accumulated cache (covers system + all prior kept stages)
        prefix_seq_len = accumulated_seq_len
        prefix_kv_refs = None
        if prefix_seq_len > 0 and len(getattr(stage_cache, "key_cache", [])) > 0 and stage_cache.key_cache[0] is not None:
            prefix_kv_refs = [(stage_cache.key_cache[l], stage_cache.value_cache[l]) for l in range(len(stage_cache.key_cache))]

        attn_for_vision = torch.ones((1, accumulated_seq_len + vision_len), dtype=torch.long, device=device)
        cache_position_vision = torch.arange(accumulated_seq_len, accumulated_seq_len + vision_len, device=device, dtype=torch.long)
        _dbg(
            f"reading stage {stage_idx} vision pass: vision_len={vision_len} prefix_seq_len={prefix_seq_len} "
            f"cache_pos=({int(cache_position_vision[0].item())},{int(cache_position_vision[-1].item())})"
        )
        with torch.no_grad():
            outputs_vision = model(
                input_ids=vision_ids.unsqueeze(0),
                attention_mask=attn_for_vision,
                past_key_values=stage_cache,
                position_ids=vision_pos.unsqueeze(1),
                cache_position=cache_position_vision,
                use_cache=True,
                return_dict=True,
                **stage_mm_kwargs_vision,
            )
        past_after_vision = stage_cache  # DynamicCache 被 model forward 原地更新

        # --- Summary forward (with grad) ---
        attn_for_summary = torch.ones((1, accumulated_seq_len + vision_len + summary_len), dtype=torch.long, device=device)
        cache_position_summary = torch.arange(
            accumulated_seq_len + vision_len,
            accumulated_seq_len + vision_len + summary_len,
            device=device,
            dtype=torch.long,
        )
        _dbg(
            f"reading stage {stage_idx} summary pass: summary_len={summary_len} "
            f"cache_pos=({int(cache_position_summary[0].item())},{int(cache_position_summary[-1].item())})"
        )
        outputs_summary = model(
            input_ids=summary_ids.unsqueeze(0),
            attention_mask=attn_for_summary,
            past_key_values=past_after_vision,
            position_ids=summary_pos.unsqueeze(1),
            cache_position=cache_position_summary,
            use_cache=True,
            return_dict=True,
            **_build_dummy_pv_for_zero3(_get_core_model(model), spatial_merge_size, device),
        )
        last_stage_logits = outputs_summary.logits[:, -1, :]  # 记录最后一个 stage 的 logits

        # --- Extract gate logits ---
        suffix_span_in_summary = None if suffix_span_local is None else (int(suffix_span_local[0] - vision_len), int(suffix_span_local[1] - vision_len))
        gate_logits_yes_no = _compute_stage_yesno_logits_qwen(
            outputs_summary.logits[0],
            0,  # row_start=0, no left-padding for bs=1
            suffix_span_in_summary,
            yes_token_id=yes_token_id,
            no_token_id=no_token_id,
        )
        gate_keep_summary = None
        if gate_logits_yes_no is not None:
            stage_yesno_logits_list.append(gate_logits_yes_no.float())
            stage_yesno_labels_list.append(-100.0 if gate_label is None else float(gate_label))
            stage_yesno_stage_indices_list.append(stage_idx)
            gate_probs = torch.softmax(gate_logits_yes_no.float(), dim=-1)
            _dbg_yesno_qwen(
                enable_stage_yesno_debug,
                f"reading stage={stage_idx} yes_logit={float(gate_logits_yes_no[0].item()):.4f} no_logit={float(gate_logits_yes_no[1].item()):.4f} yes_prob={float(gate_probs[0].item()):.4f} no_prob={float(gate_probs[1].item()):.4f} gate_label={gate_label}",
            )

        # --- Extract anchor vision KV before prune (if enabled) ---
        if keep_anchor_vision_tokens and gate_logits_yes_no is not None and vision_len > 0:
            cur_diff = float(gate_logits_yes_no[0].item()) - float(gate_logits_yes_no[1].item())
            stage_diffs[stage_idx] = cur_diff
            if cur_diff > best_vision_diff:
                # Vision KV is at [accumulated_seq_len, accumulated_seq_len + vision_len) in the cache
                # (vision forward wrote at these positions before summary forward)
                vision_kv_start = accumulated_seq_len
                vision_kv_end = vision_kv_start + vision_len
                num_layers = len(stage_cache.key_cache)
                best_vision_diff = cur_diff
                best_vision_len = vision_len
                best_vision_stage_idx = stage_idx
                best_vision_ids = vision_ids.clone()
                best_vision_kv = [
                    (stage_cache.key_cache[l][:, :, vision_kv_start:vision_kv_end, :].clone(),
                     stage_cache.value_cache[l][:, :, vision_kv_start:vision_kv_end, :].clone())
                    for l in range(num_layers)
                ]
                _dbg(f"reading stage {stage_idx} anchor vision KV saved: vision_len={vision_len} diff={cur_diff:.4f}")

        # --- Build keep_mask and prune ---
        body_keep = _build_body_cache_keep_mask_mask_only_qwen(
            body_ids,
            vision_start_id=vision_start_id,
            summary_token_ids=summary_token_ids,
        )
        summary_span_kept = _project_span_through_keep_mask_qwen(summary_span_local, body_keep)
        suffix_span_kept = _project_span_through_keep_mask_qwen(suffix_span_local, body_keep)

        # keep_mask: (1, accumulated_seq_len + vision_len + summary_len)
        # prefix portion: all True; body portion: use body_keep
        total_combined_len = accumulated_seq_len + vision_len + summary_len
        keep_mask = torch.zeros((1, total_combined_len), dtype=torch.bool, device=device)
        keep_mask[0, :accumulated_seq_len] = True
        if vision_len > 0:
            keep_mask[0, accumulated_seq_len : accumulated_seq_len + vision_len] = body_keep[:vision_len]
        if summary_len > 0:
            keep_mask[0, accumulated_seq_len + vision_len : accumulated_seq_len + vision_len + summary_len] = body_keep[vision_len:]

        # Build combined_input_ids for the prune call (1, total_combined_len)
        # We need token ids for the accumulated prefix + vision + summary
        # For the accumulated prefix portion, use a placeholder (pad_token_id) since selective_grad
        # only needs the prefix_kv_refs for the prefix, and combined_input_ids is used for pruned_ids output
        prefix_placeholder_ids = torch.full((1, accumulated_seq_len), pad_token_id, dtype=torch.long, device=device)
        combined_input_ids = torch.cat([prefix_placeholder_ids, vision_ids.unsqueeze(0), summary_ids.unsqueeze(0)], dim=1)

        _dbg_yesno_qwen(
            enable_stage_yesno_debug,
            f"reading stage={stage_idx} cache_keep={int(body_keep.sum().item())}/{body_len} summary_kept={summary_span_kept} suffix_kept={suffix_span_kept}",
        )

        pruned_past, pruned_attn, pruned_ids = drop_positions_from_cache_variable_leftpad_selective_grad(
            past_after_vision,  # stage_cache 经 vision+summary 两次 forward 原地更新后的结果
            keep_mask,
            combined_input_ids,
            pad_token_id,
            prefix_kv_refs=prefix_kv_refs,
            prefix_seq_len=prefix_seq_len,
        )
        _dbg(f"reading stage {stage_idx} selective prune done: pruned_seq_len={pruned_ids.shape[1]}")

        # --- Extract kept_cache for this stage ---
        pruned_total_len = int(pruned_past.key_cache[0].shape[2]) if len(pruned_past.key_cache) > 0 and pruned_past.key_cache[0] is not None else 0
        # Update _seen_tokens so next model forward writes KV at the correct position
        if hasattr(pruned_past, "_seen_tokens"):
            pruned_past._seen_tokens = pruned_total_len
        kept_body_count = int(body_keep.sum().item())
        if kept_body_count > 0:
            # The pruned cache row 0 contains: accumulated_prefix + kept_body tokens
            body_start_in_pruned = pruned_total_len - kept_body_count
            kept_ids = pruned_ids[0, -kept_body_count:].clone()
            # Build kept_positions from body_pos filtered by body_keep
            kept_positions = body_pos[:, body_keep].clone()
            stage_segments.append(
                StageSegmentResult(
                    stage_idx=stage_idx,
                    kept_ids=kept_ids,
                    kept_positions=kept_positions,
                    kept_cache=None,  # 不再存储 cache 片段
                    cache_start=accumulated_seq_len,  # NEW: 在 accumulated_cache 中的起始位置
                    cache_end=pruned_total_len,        # NEW: 在 accumulated_cache 中的结束位置
                    gate_enabled=bool(stage_info.get("gate_enabled", False)),
                    gate_keep_summary=gate_keep_summary,
                    gate_label=gate_label,
                    gate_logits_yes_no=gate_logits_yes_no,
                    summary_token_span=summary_span_kept,
                    suffix_token_span=suffix_span_kept,
                    stage_time_range=stage_info.get("time_range"),
                )
            )
        else:
            _dbg(f"reading stage {stage_idx} kept_body_count=0 after prune; skip append")

        # --- Update accumulated_cache for next stage ---
        accumulated_cache = pruned_past
        accumulated_seq_len = pruned_total_len

    stage_segments = sorted(stage_segments, key=lambda x: x.stage_idx)
    if forced_stage_keep_map is not None:
        stage_yesno_keep_list = [bool(forced_stage_keep_map[int(stage_idx)]) for stage_idx in stage_yesno_stage_indices_list]
        stage_yesno_action_list = [0 if keep else 1 for keep in stage_yesno_keep_list]
    else:
        stage_yesno_keep_list, stage_yesno_action_list, _ = _decide_stage_keep_mask_for_sample_qwen(
            gate_logits_yes_no_list=stage_yesno_logits_list,
            gate_labels=[None if float(label) < 0.0 else float(label) for label in stage_yesno_labels_list],
            enable_stage_gate_sampling=enable_stage_gate_sampling,
            stage_gate_sample_temperature=stage_gate_sample_temperature,
            min_candidate_stage=min_candidate_stage,
            max_candidate_stage=max_candidate_stage,
            enable_stage_yesno_debug=enable_stage_yesno_debug,
        )
    stage_keep_map = {
        int(stage_idx): bool(keep)
        for stage_idx, keep in zip(stage_yesno_stage_indices_list, stage_yesno_keep_list)
    }
    for seg in stage_segments:
        if bool(seg.gate_enabled) and int(seg.stage_idx) in stage_keep_map:
            seg.gate_keep_summary = bool(stage_keep_map[int(seg.stage_idx)])
    stage_yesno_logits, stage_yesno_labels, stage_yesno_stage_indices, stage_yesno_keep_mask, stage_yesno_actions = _stack_stage_yesno_outputs_qwen(
        stage_yesno_logits_list,
        stage_yesno_labels_list,
        stage_yesno_stage_indices_list,
        stage_yesno_keep_list,
        stage_yesno_action_list,
        device=device,
    )
    _dbg(f"reading final kept stage segments={[(seg.stage_idx, int(seg.kept_ids.numel())) for seg in stage_segments]}")
    _dbg_yesno_qwen(
        enable_stage_yesno_debug,
        f"reading stage_yesno_logits_shape={tuple(stage_yesno_logits.shape)} stage_yesno_labels={stage_yesno_labels.tolist()} stage_yesno_keep={stage_yesno_keep_mask.tolist()} stage_yesno_actions={stage_yesno_actions.tolist()}",
    )

    valid_stage_label_count = int((stage_yesno_labels >= 0).sum().item()) if isinstance(stage_yesno_labels, torch.Tensor) else 0

    # --- Append anchor vision KV to accumulated cache (if enabled) ---
    anchor_vision_len_final = 0
    if keep_anchor_vision_tokens and best_vision_kv is not None and best_vision_len > 0:
        # short_moment_only: only append vision KV when positive window around best anchor
        # has NOT expanded (size <= 1). For long moments (multiple contiguous positive stages),
        # summary tokens are sufficient — skip vision KV.
        _skip_vision_append = False
        if short_moment_only:
            _wlo = best_vision_stage_idx
            while _wlo - 1 in stage_diffs and stage_diffs[_wlo - 1] > 0:
                _wlo -= 1
            _whi = best_vision_stage_idx
            while _whi + 1 in stage_diffs and stage_diffs[_whi + 1] > 0:
                _whi += 1
            _positive_window_size = _whi - _wlo + 1
            if _positive_window_size > 1:
                _skip_vision_append = True
                _dbg(f"reading short_moment_only: positive_window={_positive_window_size} > 1 (stages {_wlo}~{_whi}), skip anchor vision KV append")
        if not _skip_vision_append:
            num_layers = len(accumulated_cache.key_cache)
            for l in range(num_layers):
                k, v = best_vision_kv[l]
                accumulated_cache.key_cache[l] = torch.cat(
                    [accumulated_cache.key_cache[l], k], dim=2)
                accumulated_cache.value_cache[l] = torch.cat(
                    [accumulated_cache.value_cache[l], v], dim=2)
            accumulated_cache._seen_tokens = accumulated_seq_len + best_vision_len
            accumulated_seq_len += best_vision_len
            anchor_vision_len_final = best_vision_len
            _dbg(f"reading anchor vision KV appended: vision_len={best_vision_len} best_vision_diff={best_vision_diff:.4f} new_accumulated_seq_len={accumulated_seq_len}")

    # --- 构建 gated visibility mask 并 inline 处理 tail ---
    pre_tail_seq_len = accumulated_seq_len
    # original_pre_tail_len is the length before anchor vision KV was appended
    original_pre_tail_len = pre_tail_seq_len - anchor_vision_len_final

    if tail_stage_meta is not None:
        tail_s, tail_e = tail_stage_meta["range"]
        tail_ids = valid_input_ids[tail_s:tail_e]
        tail_pos, tail_max_pos = _compute_body_positions_single_stage(
            body_ids=tail_ids,
            stage_video_count=0,
            base_offset=max_pos_so_far + 1,
            video_grid_thw_single=video_grid_thw,
            second_per_grid_ts_single=None,
            video_token_id=video_token_id,
            spatial_merge_size=spatial_merge_size,
        )
        if tail_ids.numel() > 0:
            max_pos_so_far = max(max_pos_so_far, tail_max_pos)

            # 构建 gated prefix visibility mask (不含 anchor vision 部分)
            prefix_visibility = _build_gated_prefix_visibility_mask_qwen(
                stage_segments, original_pre_tail_len, device)
            # 追加 anchor vision 的 visibility (全 1)
            if anchor_vision_len_final > 0:
                anchor_vis = torch.ones((1, anchor_vision_len_final), dtype=torch.long, device=device)
                prefix_visibility = torch.cat([prefix_visibility, anchor_vis], dim=1)
            tail_attn = torch.ones((1, tail_ids.numel()), dtype=torch.long, device=device)
            full_attention_mask = torch.cat([prefix_visibility, tail_attn], dim=1)
            cache_position = torch.arange(
                pre_tail_seq_len, pre_tail_seq_len + tail_ids.numel(), device=device, dtype=torch.long)
            _dbg_yesno_qwen(
                enable_stage_yesno_debug,
                f"reading tail forward inline: prefix_len={pre_tail_seq_len} anchor_vision_len={anchor_vision_len_final} tail_len={int(tail_ids.numel())} visible_prefix={int(prefix_visibility.sum().item())}",
            )

            outputs_tail = model(
                input_ids=tail_ids.unsqueeze(0),
                attention_mask=full_attention_mask,
                past_key_values=accumulated_cache,
                position_ids=tail_pos.unsqueeze(1),
                cache_position=cache_position,
                use_cache=True,
                return_dict=True,
                **_build_dummy_pv_for_zero3(_get_core_model(model), spatial_merge_size, device),
            )
            next_logits = outputs_tail.logits[:, -1, :]

            # 构建 final_input_ids
            all_ids_parts = [seg.kept_ids for seg in stage_segments if seg.kept_ids.numel() > 0]
            if anchor_vision_len_final > 0 and best_vision_ids is not None:
                all_ids_parts.append(best_vision_ids)
            all_ids_parts.append(tail_ids)
            final_input_ids = torch.cat(all_ids_parts, dim=0).unsqueeze(0)

            _dbg_yesno_diag(
                enable_stage_yesno_debug,
                f"{diag_prefix}reading-result branch=tail tail_stage_idx={int(tail_stage_meta['stage_idx'])} tail_len={int(tail_ids.numel())} kept_stage_segments={[(seg.stage_idx, int(seg.kept_ids.numel())) for seg in stage_segments]} stage_yesno_shape={tuple(stage_yesno_logits.shape)} valid_stage_labels={valid_stage_label_count} pre_tail_seq_len={pre_tail_seq_len} anchor_vision_len={anchor_vision_len_final} final_prompt_len={int(final_input_ids.shape[1])}",
            )
            return SingleSamplePrefillResult(
                final_cache=accumulated_cache,
                final_input_ids=final_input_ids,
                final_attention_mask=full_attention_mask,
                next_logits=next_logits,
                max_pos_so_far=max_pos_so_far,
                pre_tail_seq_len=pre_tail_seq_len,
                stage_segments=stage_segments,
                stage_yesno_logits=stage_yesno_logits,
                stage_yesno_labels=stage_yesno_labels,
                stage_yesno_stage_indices=stage_yesno_stage_indices,
                stage_yesno_keep_mask=stage_yesno_keep_mask,
                stage_yesno_actions=stage_yesno_actions,
                anchor_vision_len=anchor_vision_len_final,
            )

    # No-tail fallback: 用主循环最后一个 stage 的 logits
    if last_stage_logits is None:
        raise ValueError("Reading mode: no stage was processed and no tail stage found.")

    all_ids_parts = [seg.kept_ids for seg in stage_segments if seg.kept_ids.numel() > 0]
    if anchor_vision_len_final > 0 and best_vision_ids is not None:
        all_ids_parts.append(best_vision_ids)
    final_input_ids = torch.cat(all_ids_parts, dim=0).unsqueeze(0) if all_ids_parts else torch.empty((1, 0), dtype=torch.long, device=device)
    prefix_visibility = _build_gated_prefix_visibility_mask_qwen(stage_segments, original_pre_tail_len, device)
    if anchor_vision_len_final > 0:
        anchor_vis = torch.ones((1, anchor_vision_len_final), dtype=torch.long, device=device)
        prefix_visibility = torch.cat([prefix_visibility, anchor_vis], dim=1)
    final_attention_mask = prefix_visibility

    _dbg_yesno_diag(
        enable_stage_yesno_debug,
        f"{diag_prefix}reading-result branch=no_tail kept_stage_segments={[(seg.stage_idx, int(seg.kept_ids.numel())) for seg in stage_segments]} stage_yesno_shape={tuple(stage_yesno_logits.shape)} valid_stage_labels={valid_stage_label_count} pre_tail_seq_len={pre_tail_seq_len} anchor_vision_len={anchor_vision_len_final}",
    )

    return SingleSamplePrefillResult(
        final_cache=accumulated_cache,
        final_input_ids=final_input_ids,
        final_attention_mask=final_attention_mask,
        next_logits=last_stage_logits,
        max_pos_so_far=max_pos_so_far,
        pre_tail_seq_len=pre_tail_seq_len,
        stage_segments=stage_segments,
        stage_yesno_logits=stage_yesno_logits,
        stage_yesno_labels=stage_yesno_labels,
        stage_yesno_stage_indices=stage_yesno_stage_indices,
        stage_yesno_keep_mask=stage_yesno_keep_mask,
        anchor_vision_len=anchor_vision_len_final,
    )

class Qwen2VLGRPOTrainer_Video_HNX_V6_K_STAGE_PARALLEL(Trainer):
    """
    Trainer for the Group Relative Policy Optimization (GRPO) method. This algorithm was initially proposed in the
    paper [DeepSeekMath: Pushing the Limits of Mathematical Reasoning in Open Language Models](https://huggingface.co/papers/2402.03300).

    Example:

    ```python
    from datasets import load_dataset
    from trl import GRPOTrainer

    dataset = load_dataset("trl-lib/tldr", split="train")

    trainer = GRPOTrainer(
        model="Qwen/Qwen2-0.5B-Instruct",
        reward_funcs="weqweasdas/RM-Gemma-2B",
        train_dataset=dataset,
    )

    trainer.train()
    ```

    Args:
        model (`Union[str, PreTrainedModel]`):
            Model to be trained. Can be either:

            - A string, being the *model id* of a pretrained model hosted inside a model repo on huggingface.co, or
              a path to a *directory* containing model weights saved using
              [`~transformers.PreTrainedModel.save_pretrained`], e.g., `'./my_model_directory/'`. The model is
              loaded using [`~transformers.AutoModelForCausalLM.from_pretrained`] with the keywork arguments
              in `args.model_init_kwargs`.
            - A [`~transformers.PreTrainedModel`] object. Only causal language models are supported.
        reward_funcs (`Union[RewardFunc, list[RewardFunc]]`):
            Reward functions to be used for computing the rewards. To compute the rewards, we call all the reward
            functions with the prompts and completions and sum the rewards. Can be either:

            - A single reward function, such as:
                - A string: The *model ID* of a pretrained model hosted inside a model repo on huggingface.co, or a
                path to a *directory* containing model weights saved using
                [`~transformers.PreTrainedModel.save_pretrained`], e.g., `'./my_model_directory/'`. The model is loaded
                using [`~transformers.AutoModelForSequenceClassification.from_pretrained`] with `num_labels=1` and the
                keyword arguments in `args.model_init_kwargs`.
                - A [`~transformers.PreTrainedModel`] object: Only sequence classification models are supported.
                - A custom reward function: The function is provided with the prompts and the generated completions,
                  plus any additional columns in the dataset. It should return a list of rewards. For more details, see
                  [Using a custom reward function](#using-a-custom-reward-function).
            - A list of reward functions, where each item can independently be any of the above types. Mixing different
            types within the list (e.g., a string model ID and a custom reward function) is allowed.
        args ([`GRPOConfig`], *optional*, defaults to `None`):
            Configuration for this trainer. If `None`, a default configuration is used.
        train_dataset ([`~datasets.Dataset`] or [`~datasets.IterableDataset`]):
            Dataset to use for training. It must include a column `"prompt"`. Any additional columns in the dataset is
            ignored. The format of the samples can be either:

            - [Standard](dataset_formats#standard): Each sample contains plain text.
            - [Conversational](dataset_formats#conversational): Each sample contains structured messages (e.g., role
              and content).
        eval_dataset ([`~datasets.Dataset`], [`~datasets.IterableDataset`] or `dict[str, Union[Dataset, IterableDataset]]`):
            Dataset to use for evaluation. It must meet the same requirements as `train_dataset`.
        processing_class ([`~transformers.PreTrainedTokenizerBase`], *optional*, defaults to `None`):
            Processing class used to process the data. The padding side must be set to "left". If `None`, the
            processing class is loaded from the model's name with [`~transformers.AutoTokenizer.from_pretrained`].
        reward_processing_classes (`Union[PreTrainedTokenizerBase, list[PreTrainedTokenizerBase]]`, *optional*, defaults to `None`):
            Processing classes corresponding to the reward functions specified in `reward_funcs`. Can be either:

            - A single processing class: Used when `reward_funcs` contains only one reward function.
            - A list of processing classes: Must match the order and length of the reward functions in `reward_funcs`.
            If set to `None`, or if an element of the list corresponding to a [`~transformers.PreTrainedModel`] is
            `None`, the tokenizer for the model is automatically loaded using [`~transformers.AutoTokenizer.from_pretrained`].
            For elements in `reward_funcs` that are custom reward functions (not [`~transformers.PreTrainedModel`]),
            the corresponding entries in `reward_processing_classes` are ignored.
        callbacks (list of [`~transformers.TrainerCallback`], *optional*, defaults to `None`):
            List of callbacks to customize the training loop. Will add those to the list of default callbacks
            detailed in [here](https://huggingface.co/docs/transformers/main_classes/callback).

            If you want to remove one of the default callbacks used, use the [`~transformers.Trainer.remove_callback`]
            method.
        optimizers (`tuple[torch.optim.Optimizer, torch.optim.lr_scheduler.LambdaLR]`, *optional*, defaults to `(None, None)`):
            A tuple containing the optimizer and the scheduler to use. Will default to an instance of [`AdamW`] on your
            model and a scheduler given by [`get_linear_schedule_with_warmup`] controlled by `args`.
        peft_config ([`~peft.PeftConfig`], *optional*, defaults to `None`):
            PEFT configuration used to wrap the model. If `None`, the model is not wrapped.
    """

    def __init__(
        self,
        model: Union[str, PreTrainedModel],
        reward_funcs: Union[RewardFunc, list[RewardFunc]],
        args: GRPOConfig = None,
        train_dataset: Optional[Union[Dataset, IterableDataset]] = None,
        eval_dataset: Optional[Union[Dataset, IterableDataset, dict[str, Union[Dataset, IterableDataset]]]] = None,
        processing_class: Optional[PreTrainedTokenizerBase] = None,
        reward_processing_classes: Optional[Union[PreTrainedTokenizerBase, list[PreTrainedTokenizerBase]]] = None,
        callbacks: Optional[list[TrainerCallback]] = None,
        optimizers: tuple[Optional[torch.optim.Optimizer], Optional[torch.optim.lr_scheduler.LambdaLR]] = (None, None),
        peft_config: Optional["PeftConfig"] = None,
        max_pixels: Optional[int] = 12845056,
        min_pixels: Optional[int] = 3136,
        attn_implementation: str = "flash_attention_2",
    ):
        # Arg
        if args is None:
            model_name = model if isinstance(model, str) else model.config._name_or_path
            model_name = model_name.split("/")[-1]
            args = GRPOConfig(f"{model_name}-GRPO")
        self.stage = args.stage
        self.apply_off_policy_rollout = args.apply_off_policy_rollout
        self.video_first = args.video_first
        self.prompt_split = getattr(args, "prompt_split", False)
        self.pure_for_accuracy = args.pure_for_accuracy
        self.pure_for_CoT = args.pure_for_CoT
        self.enhance_off_policy = args.enhance_off_policy
        self.do_reward_transform = args.do_reward_transform
        self.hard_case_no_off_policy = args.hard_case_no_off_policy
        self.print_debug = args.print_debug
        self.visual_compression = args.visual_compression
        self.summary_text = args.summary_text.strip()
        self.summary_num = args.summary_num
        self.use_new_summary_token = args.use_new_summary_token
        self.instruction_prefix = args.instruction_prefix
        self.drop_the_summary_token = args.drop_the_summary_token
        self.enable_window_curriculum = args.enable_window_curriculum
        self.group_by_video_duration = args.group_by_video_duration
        self.duration_bucket_size_multiplier = args.duration_bucket_size_multiplier
        self.grow_ratio = args.grow_ratio
        self.base_window_frames = getattr(args, "base_window_frames", 60)
        self.grow_every_steps = args.grow_every_steps
        self.summary_interval_frame_num = args.summary_interval_frame_num
        self.max_summary_with_grad_num = getattr(args, "max_summary_with_grad_num", None)
        self.step_to_drop_video_with_grad = getattr(args, "step_to_drop_video_with_grad", None)
        self.use_origin_time = getattr(args, "use_origin_time", True)
        self.max_block = getattr(args, "max_block", 10)
        self.reading_max_frame = getattr(args, "reading_max_frame", 800)
        # writing_min_frame / writing_max_frame / reading_frame: fallback to summary_interval_frame_num if not provided
        _sifn = self.summary_interval_frame_num
        self.writing_min_frame = getattr(args, "writing_min_frame", None) or _sifn
        self.writing_max_frame = getattr(args, "writing_max_frame", None) or _sifn
        self.reading_frame = getattr(args, "reading_frame", None) or _sifn
        self.enable_stage_yesno_gate = getattr(args, "enable_stage_yesno_gate", True)
        self.stage_yesno_suffix_text = getattr(args, "stage_yesno_suffix_text", " Is the video related to the event?<|im_end|><|im_start|>assistant")
        self.min_candidate_stage = max(1, int(getattr(args, "min_candidate_stage", 4)))
        self.max_candidate_stage = max(self.min_candidate_stage, int(getattr(args, "max_candidate_stage", 8)))
        self.anchor_selection_strategy = str(getattr(args, "anchor_selection_strategy", "centered"))
        self.anchor_min_window = max(1, int(getattr(args, "anchor_min_window", 4)))
        self.enable_stage_gate_sampling = bool(getattr(args, "enable_stage_gate_sampling", True))
        self.stage_gate_sample_temperature = float(getattr(args, "stage_gate_sample_temperature", 1.0))
        self.anchor_reward_weight = float(getattr(args, "anchor_reward_weight", 0.1))
        self.grounding_loss_weight = float(getattr(args, "grounding_loss_weight", 1.0))
        self.anchor_visible_stage_num = max(1, int(getattr(args, "anchor_visible_stage_num", 5)))
        self.enable_stage_yesno_debug = bool(getattr(args, "enable_stage_yesno_debug", self.print_debug))
        self.keep_anchor_vision_tokens = bool(getattr(args, "keep_anchor_vision_tokens", False))
        self.short_moment_only = bool(getattr(args, "short_moment_only", False))
        self.out_of_window_penalty_lambda = float(getattr(args, "out_of_window_penalty_lambda", 0.3))

        print(f'enable_window_curriculum: {self.enable_window_curriculum}')
        print(f'hard_case_no_off_policy: {self.hard_case_no_off_policy}')
        print(f'apply_off_policy_rollout: {self.apply_off_policy_rollout}')
        print(f'stage: {self.stage}')
        print(f'enhance_off_policy: {self.enhance_off_policy}')
        print(f'do_reward_transform: {self.do_reward_transform}')
        print(f'hard_case_no_off_policy: {self.hard_case_no_off_policy}')
        print(f'video_first: {self.video_first}')
        print(f'prompt_split: {self.prompt_split}')
        print(f'pure_for_accuracy: {self.pure_for_accuracy}')
        print(f'pure_for_CoT: {self.pure_for_CoT}')
        print(f'print_debug: {self.print_debug}')
        print(f'visual_compression: {self.visual_compression}')
        print(f'summary_text: {self.summary_text}')
        print(f'use_new_summary_token: {self.use_new_summary_token}')
        print(f'instruction_prefix: {self.instruction_prefix}')
        print(f'drop_the_summary_token: {self.drop_the_summary_token}')
        print(f'grow_ratio: {self.grow_ratio}')
        print(f'base_window_frames: {self.base_window_frames}')
        print(f'grow_every_steps: {self.grow_every_steps}')
        print(f'summary_interval_frame_num: {self.summary_interval_frame_num}')
        print(f'max_summary_with_grad_num: {self.max_summary_with_grad_num}')
        print(f'step_to_drop_video_with_grad: {self.step_to_drop_video_with_grad}')
        print(f'use_origin_time: {self.use_origin_time}')
        print(f'max_block: {self.max_block}')
        print(f'reading_max_frame: {self.reading_max_frame}')
        print(f'writing_min_frame: {self.writing_min_frame}')
        print(f'writing_max_frame: {self.writing_max_frame}')
        print(f'reading_frame: {self.reading_frame}')
        print(f'enable_stage_yesno_gate: {self.enable_stage_yesno_gate}')
        print(f'stage_yesno_suffix_text: {self.stage_yesno_suffix_text}')
        print(f'min_candidate_stage: {self.min_candidate_stage}')
        print(f'max_candidate_stage: {self.max_candidate_stage}')
        print(f'anchor_selection_strategy: {self.anchor_selection_strategy}')
        print(f'anchor_min_window: {self.anchor_min_window}')
        print(f'enable_stage_gate_sampling: {self.enable_stage_gate_sampling}')
        print(f'stage_gate_sample_temperature: {self.stage_gate_sample_temperature}')
        print(f'anchor_reward_weight: {self.anchor_reward_weight}')
        print(f'grounding_loss_weight: {self.grounding_loss_weight}')
        print(f'anchor_visible_stage_num: {self.anchor_visible_stage_num}')
        print(f'enable_stage_yesno_debug: {self.enable_stage_yesno_debug}')
        print(f'keep_anchor_vision_tokens: {self.keep_anchor_vision_tokens}')
        print(f'short_moment_only: {self.short_moment_only}')
        print(f'out_of_window_penalty_lambda: {self.out_of_window_penalty_lambda}')

        # Models
        # Trained model
        model_init_kwargs = args.model_init_kwargs or {}
        model_init_kwargs["attn_implementation"] = attn_implementation

        # ---------- Detect MiCS in DeepSpeed config ----------
        ds_config_path_or_dict = getattr(args, "deepspeed", None)
        use_mics = False
        if ds_config_path_or_dict is not None:
            if isinstance(ds_config_path_or_dict, str):
                with open(ds_config_path_or_dict, "r") as f:
                    _ds_cfg = json.load(f)
            else:
                _ds_cfg = ds_config_path_or_dict
            zero_cfg = _ds_cfg.get("zero_optimization", {})
            use_mics = "mics_shard_size" in zero_cfg
            if use_mics:
                print(f"[HNX debug] MiCS detected (mics_shard_size={zero_cfg['mics_shard_size']})")

        _model_type = None  # 初始化，防止 else 分支未定义
        if isinstance(model, str):
            model_id = model
            torch_dtype = model_init_kwargs.get("torch_dtype")
            if isinstance(torch_dtype, torch.dtype) or torch_dtype == "auto" or torch_dtype is None:
                pass  # torch_dtype is already a torch.dtype or "auto" or None
            elif isinstance(torch_dtype, str):  # it's a str, but not "auto"
                torch_dtype = getattr(torch, torch_dtype)
                model_init_kwargs["torch_dtype"] = torch_dtype
            else:
                raise ValueError(
                    "Invalid `torch_dtype` passed to `GRPOConfig`. Expected either 'auto' or a string representing "
                    f"a `torch.dtype` (e.g., 'float32'), but got {torch_dtype}."
                )
            # Disable caching if gradient checkpointing is enabled (not supported)
            # model_init_kwargs["use_cache"] = (
            #     False if args.gradient_checkpointing else model_init_kwargs.get("use_cache")
            # )
            model_init_kwargs["use_cache"] = (
                False if args.gradient_checkpointing else model_init_kwargs.get("use_cache", True)
            )

            # When using MiCS, temporarily disable the global deepspeed zero3 flag so that
            # from_pretrained() does NOT wrap model creation inside deepspeed.zero.Init().
            # We will use MiCS_Init afterwards to do the correct MiCS-aware partitioning.
            _hf_ds_config_backup = None
            if use_mics:
                from transformers.integrations.deepspeed import (
                    _hf_deepspeed_config_weak_ref,
                    unset_hf_deepspeed_config,
                    set_hf_deepspeed_config,
                )
                _hf_ds_config_backup = (
                    _hf_deepspeed_config_weak_ref() if _hf_deepspeed_config_weak_ref is not None else None
                )
                unset_hf_deepspeed_config()
                print("[HNX] Temporarily disabled is_deepspeed_zero3_enabled() for from_pretrained "
                      "to avoid standard zero.Init() — MiCS_Init will be used instead.")

            # 读取 config.json 中的 model_type，用于 checkpoint 路径名不含模型关键字时的 fallback 判断
            _config_path = os.path.join(model_id, "config.json") if os.path.isdir(model_id) else None
            _model_type = None
            if _config_path and os.path.exists(_config_path):
                with open(_config_path, "r") as _f:
                    _model_type = json.load(_f).get("model_type", None)

            if "Qwen2-VL" in model_id or _model_type == "qwen2_vl":
                if Qwen2VLForConditionalGeneration is None:
                    raise ImportError("Qwen2VLForConditionalGeneration is unavailable in the current transformers build.")
                model = Qwen2VLForConditionalGeneration.from_pretrained(model, **model_init_kwargs)
            elif "Qwen2.5" in model_id or _model_type == "qwen2_5_vl":
                if Qwen2_5_VLForConditionalGeneration is None:
                    raise ImportError("Qwen2_5_VLForConditionalGeneration is unavailable in the current transformers build.")
                model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
                    model, 
                    torch_dtype=torch.bfloat16,
                    use_sliding_window=False,
                    **model_init_kwargs
                    )
            elif "Aria" in model_id:
                if AriaForConditionalGeneration is None:
                    raise ImportError("AriaForConditionalGeneration is unavailable in the current transformers build.")
                model_init_kwargs.pop("use_cache")
                model = AriaForConditionalGeneration.from_pretrained(model, **model_init_kwargs)
            else:
                model = AutoModelForCausalLM.from_pretrained(model, **model_init_kwargs)

            # Restore the global deepspeed config after from_pretrained
            if use_mics and _hf_ds_config_backup is not None:
                set_hf_deepspeed_config(_hf_ds_config_backup)
                print("[HNX] Restored is_deepspeed_zero3_enabled() after from_pretrained.")
        else:
            model_id = model.config._name_or_path
            if args.model_init_kwargs is not None:
                raise ValueError(
                    "You passed `model_init_kwargs` to the `GRPOConfig`, but your model is already instantiated. "
                    "This argument can only be used when the `model` argument is a string."
                )

        # ---------- Apply MiCS_Init ----------
        if use_mics:
            from deepspeed.runtime.zero.mics import MiCS_Init
            # Resolve "auto" fields in DS config before passing to MiCS_Init,
            # because MiCS_Init -> DeepSpeedConfig doesn't understand "auto" and
            # would treat both fp16.enabled="auto" and bf16.enabled="auto" as True.
            import copy
            _mics_cfg = copy.deepcopy(_ds_cfg)
            _use_bf16 = (args.bf16 if hasattr(args, "bf16") else False)
            _use_fp16 = (args.fp16 if hasattr(args, "fp16") else False)
            if "fp16" in _mics_cfg:
                _mics_cfg["fp16"]["enabled"] = _use_fp16
            if "bf16" in _mics_cfg:
                _mics_cfg["bf16"]["enabled"] = _use_bf16
            # Also resolve other "auto" fields to avoid DeepSpeedConfig complaints
            if _mics_cfg.get("gradient_accumulation_steps") == "auto":
                _mics_cfg["gradient_accumulation_steps"] = args.gradient_accumulation_steps
            if _mics_cfg.get("gradient_clipping") == "auto":
                _mics_cfg["gradient_clipping"] = args.max_grad_norm if hasattr(args, "max_grad_norm") else 1.0
            _micro_bs = getattr(args, "per_device_train_batch_size", 1) or 1
            _grad_acc = getattr(args, "gradient_accumulation_steps", 1) or 1
            _world_size = int(os.environ.get("WORLD_SIZE", "1"))
            if _mics_cfg.get("train_micro_batch_size_per_gpu") == "auto":
                _mics_cfg["train_micro_batch_size_per_gpu"] = _micro_bs
            if _mics_cfg.get("train_batch_size") == "auto":
                _mics_cfg["train_batch_size"] = _micro_bs * _grad_acc * _world_size
            # Resolve "auto" in zero_optimization sub-fields
            _zo = _mics_cfg.get("zero_optimization", {})
            _hidden = getattr(model.config, "hidden_size", 4096)
            for _k in ["reduce_bucket_size", "stage3_prefetch_bucket_size", "stage3_param_persistence_threshold"]:
                if _zo.get(_k) == "auto":
                    _zo[_k] = _hidden * _hidden
            # If mics_shard_size fits within a single node, hierarchical allgather
            # is not needed and will trigger an assertion error in mics_utils.py.
            _shard_size = _zo.get("mics_shard_size", 8)
            _gpus_per_node = int(os.environ.get("LOCAL_WORLD_SIZE", "8"))
            if _shard_size <= _gpus_per_node and _zo.get("mics_hierarchical_params_gather", False):
                print(f"[HNX] mics_shard_size({_shard_size}) <= gpus_per_node({_gpus_per_node}), "
                      f"disabling mics_hierarchical_params_gather for MiCS_Init")
                _zo["mics_hierarchical_params_gather"] = False

            print(f"[HNX] Applying MiCS_Init (bf16={_use_bf16}, fp16={_use_fp16}, "
                  f"shard_size={_shard_size}, hierarchical={_zo.get('mics_hierarchical_params_gather', False)})...")
            MiCS_Init(module=model, config_dict_or_path=_mics_cfg)
            _fp = next(model.parameters())
            assert hasattr(_fp, "comm"), "MiCS_Init failed"
            print(f"[HNX] MiCS OK shard={_fp.comm.param_shard_size}")

        #---------------------------------hnx-start---------------------------------
        self.beta = float(args.kl_beta)
        self.use_kl = bool(self.beta != 0.0)
        self.use_peft_reference = bool(self.use_kl and peft_config is not None)
        print(f'[HNX debug] use kl_beta directly: {self.beta}')
        print(f'[HNX debug] use_kl: {self.use_kl}')
        #---------------------------------hnx-end---------------------------------

        if peft_config is not None:
            model = get_peft_model(model, peft_config)

        # Reference model
        # NOTE:
        # - In vanilla GRPO, a separate frozen reference model is used.
        # - When PEFT is enabled, we can reuse the same base weights and compute reference logps by disabling adapters
        #   (`disable_adapter()`), which avoids loading a second full model copy (critical for ZeRO-3 memory).
        if not self.use_kl:
            self.ref_model = None
            print(f'[HNX debug] skip reference model because kl_beta=0')
        elif peft_config is not None:
            self.ref_model = None
            print(f'[HNX debug] use the same model for reference model')
        elif getattr(args, "deepspeed", None) is not None:
            if "Qwen2-VL" in model_id or _model_type == "qwen2_vl":
                if Qwen2VLForConditionalGeneration is None:
                    raise ImportError("Qwen2VLForConditionalGeneration is unavailable in the current transformers build.")
                self.ref_model = Qwen2VLForConditionalGeneration.from_pretrained(model_id, **model_init_kwargs)
            elif "Qwen2.5" in model_id or _model_type == "qwen2_5_vl":
                if Qwen2_5_VLForConditionalGeneration is None:
                    raise ImportError("Qwen2_5_VLForConditionalGeneration is unavailable in the current transformers build.")
                self.ref_model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
                    model_id, 
                    torch_dtype=torch.bfloat16,
                    use_sliding_window=False,
                    **model_init_kwargs
                    )
            elif "Aria" in model_id:
                if AriaForConditionalGeneration is None:
                    raise ImportError("AriaForConditionalGeneration is unavailable in the current transformers build.")
                self.ref_model = AriaForConditionalGeneration.from_pretrained(model_id, **model_init_kwargs)
            else:
                self.ref_model = AutoModelForCausalLM.from_pretrained(model_id, **model_init_kwargs)
            print(f'[HNX debug] create a reference model based on the initial model with deepspeed enabled')
        else:
            print(f'[HNX debug] create a reference model based on the initial model')
            # If PEFT configuration is not provided, create a reference model based on the initial model.
            self.ref_model = create_reference_model(model)

        # Processing class
        _is_qwen_vl = ("Qwen2-VL" in model_id or "Qwen2.5" in model_id
                        or _model_type in ("qwen2_vl", "qwen2_5_vl"))
        if _is_qwen_vl:
            replace_timelabel()
            replace_sample_k_stage_parallel()
        _is_aria = "Aria" in model_id
        if processing_class is None:
            if _is_qwen_vl or _is_aria:
                processing_class = AutoProcessor.from_pretrained(model_id)
                pad_token_id = processing_class.tokenizer.pad_token_id
                processing_class.pad_token_id = pad_token_id
                processing_class.eos_token_id = processing_class.tokenizer.eos_token_id
                if _is_qwen_vl:
                    processing_class.image_processor.max_pixels = max_pixels
                    processing_class.image_processor.min_pixels = min_pixels
            else:
                processing_class = AutoTokenizer.from_pretrained(model.config._name_or_path, padding_side="left")
                pad_token_id = processing_class.pad_token_id

        # tokenizer = AutoTokenizer.from_pretrained(model.config._name_or_path)
        # self.tokenizer = tokenizer




        # # ... processing_class 已经创建好之后
        # if self.use_new_summary_token:
        #     tokenizer = processing_class.tokenizer if hasattr(processing_class, "tokenizer") else processing_class

        #     num_added = tokenizer.add_special_tokens({
        #         "additional_special_tokens": [AddedToken("<summary>", special=True, normalized=False)]
        #     })
        #     if num_added > 0:
        #         model.resize_token_embeddings(len(tokenizer))
        #         if getattr(self, "ref_model", None) is not None:
        #             self.ref_model.resize_token_embeddings(len(tokenizer))

        #     self.summary_token_id = tokenizer.convert_tokens_to_ids("<summary>")

        #     print(f'[HNX debug] summary_token_id: {self.summary_token_id}')


        # if self.summary_num > 0:
        #     tokenizer = processing_class.tokenizer if hasattr(processing_class, "tokenizer") else processing_class
        #     SUMMARY_PLACEHOLDER = "<|SUMMARY_PLACEHOLDER_TOKEN|>"
        #     # 只需要在构建 processor/tokenizer/model 的地方做一次：
        #     if SUMMARY_PLACEHOLDER not in tokenizer.get_vocab():
        #         tokenizer.add_special_tokens({"additional_special_tokens": [SUMMARY_PLACEHOLDER]})
        #         model.resize_token_embeddings(len(tokenizer))  # 重要：否则 embedding size 不匹配
        #     print(f'[HNX debug] summary_placeholder_token_id: {tokenizer.convert_tokens_to_ids("<|SUMMARY_PLACEHOLDER_TOKEN|>")}')

        tokenizer_for_yesno = processing_class.tokenizer if hasattr(processing_class, "tokenizer") else processing_class
        self.stage_yes_token_text = "Yes"
        self.stage_no_token_text = "No"
        yes_ids = tokenizer_for_yesno.encode(self.stage_yes_token_text, add_special_tokens=False)
        no_ids = tokenizer_for_yesno.encode(self.stage_no_token_text, add_special_tokens=False)
        suffix_ids = tokenizer_for_yesno.encode(self.stage_yesno_suffix_text, add_special_tokens=False)
        if len(yes_ids) != 1 or len(no_ids) != 1:
            raise ValueError(f"Expected single-token encodings for leading-space Yes/No, got yes_ids={yes_ids}, no_ids={no_ids}")
        self.stage_yes_token_id = int(yes_ids[0])
        self.stage_no_token_id = int(no_ids[0])
        self.stage_suffix_token_ids = suffix_ids
        print(f'stage_yes_token_id: {self.stage_yes_token_id}')
        print(f'stage_no_token_id: {self.stage_no_token_id}')
        print(f'stage_suffix_token_ids: {self.stage_suffix_token_ids}')

        # Reward functions
        if not isinstance(reward_funcs, list):
            reward_funcs = [reward_funcs]
        for i, reward_func in enumerate(reward_funcs):
            if isinstance(reward_func, str):
                reward_funcs[i] = AutoModelForSequenceClassification.from_pretrained(
                    reward_func, num_labels=1, **model_init_kwargs
                )
        self.reward_funcs = reward_funcs

        # Reward processing class
        if reward_processing_classes is None:
            reward_processing_classes = [None] * len(reward_funcs)
        elif not isinstance(reward_processing_classes, list):
            reward_processing_classes = [reward_processing_classes]
        else:
            if len(reward_processing_classes) != len(reward_funcs):
                raise ValueError("The number of reward processing classes must match the number of reward functions.")

        for i, (reward_processing_class, reward_func) in enumerate(zip(reward_processing_classes, reward_funcs)):
            if isinstance(reward_func, PreTrainedModel):
                if reward_processing_class is None:
                    reward_processing_class = AutoTokenizer.from_pretrained(reward_func.config._name_or_path)
                if reward_processing_class.pad_token_id is None:
                    reward_processing_class.pad_token = reward_processing_class.eos_token
                # The reward model computes the reward for the latest non-padded token in the input sequence.
                # So it's important to set the pad token ID to the padding token ID of the processing class.
                reward_func.config.pad_token_id = reward_processing_class.pad_token_id
                reward_processing_classes[i] = reward_processing_class
        self.reward_processing_classes = reward_processing_classes

        # Data collator
        def data_collator(features):  # No data collation is needed in GRPO
            return features

        # Training arguments
        self.max_prompt_length = args.max_prompt_length
        self.max_completion_length = args.max_completion_length  # = |o_i| in the GRPO paper
        print(self.max_completion_length)
        self.num_generations = args.num_generations  # = G in the GRPO paper
        if self.stage == 1 and self.apply_off_policy_rollout:
            n_gen = self.num_generations-1
        elif self.stage == 1 or self.stage == 2:
            n_gen = self.num_generations
        else:
            raise ValueError(f"Invalid stage: {self.stage}")

        self.generation_config = GenerationConfig(
            max_new_tokens=self.max_completion_length,
            do_sample=True,  
            temperature=1, # HACK
            num_return_sequences=n_gen,
            pad_token_id=pad_token_id,
        )

        # The trainer estimates the number of FLOPs (floating-point operations) using the number of elements in the
        # input tensor associated with the key "input_ids". However, in GRPO, the sampled data does not include the
        # "input_ids" key. Instead, the available keys is "prompt". As a result, the trainer issues the warning:
        # "Could not estimate the number of tokens of the input, floating-point operations will not be computed." To
        # suppress this warning, we set the "estimate_tokens" key in the model's "warnings_issued" dictionary to True.
        # This acts as a flag to indicate that the warning has already been issued.
        model.warnings_issued["estimate_tokens"] = True

        # Initialize the metrics
        self._metrics = defaultdict(list)
        self._timing_step_start = None
        self._timing_step_id = None
        self._timing_decode_preprocess = 0.0
        self._timing_generate_rollout = 0.0
        self._timing_get_logps = 0.0
        self._timing_reward_advantage = 0.0
        self._timing_compute_loss_calls = 0


        #train_dataset[0] {'problem': 'the person puts the cup down', 'solution': [6.9, 15.0], 'video_path': 'data/charades_sta/videos/7HWK2.mp4', 'durations': 39.47, 'preprocessed_path': './Charades_preprocessed_data_maxpix_3584/train/7HWK2_1'}
        super().__init__(
            model=model,
            args=args,
            data_collator=data_collator,
            train_dataset=train_dataset,
            eval_dataset=eval_dataset,
            processing_class=processing_class,
            callbacks=callbacks,
            optimizers=optimizers,
        )

        # Gradient accumulation requires scaled loss. Normally, loss scaling in the parent class depends on whether the
        # model accepts loss-related kwargs. Since we compute our own loss, this check is irrelevant. We set
        # self.model_accepts_loss_kwargs to False to enable scaling.
        self.model_accepts_loss_kwargs = False

        if self.ref_model is not None:
            if self.is_deepspeed_enabled:
                self.ref_model = self._prepare_deepspeed_ref_model(self.ref_model, self.accelerator)
            else:
                self.ref_model = self.accelerator.prepare_model(self.ref_model, evaluation_mode=True)

        for i, reward_func in enumerate(self.reward_funcs):
            if isinstance(reward_func, PreTrainedModel):
                self.reward_funcs[i] = self.accelerator.prepare_model(reward_func, evaluation_mode=True)

        # Register debug timing callback after Trainer internals are ready.
        self.add_callback(StepPhaseTimingCallback(self))
        self._latest_stage_yesno_logits = None
        self._latest_stage_yesno_labels = None
        self._latest_stage_yesno_stage_indices = None
        self._latest_stage_yesno_keep_mask = None
        self._latest_stage_yesno_actions = None
        self._latest_stage_yesno_action_valid_mask = None
        self._latest_stage_yesno_entropy = None
        self._latest_stage_suffix_full_logits = None

    @staticmethod
    def _prepare_deepspeed_ref_model(model, accelerator):
        """
        Prepare ref_model for DeepSpeed without MiCS config.
        MiCS requires parameters initialized under MiCS_Init context, but ref_model
        is a pre-loaded model that doesn't go through MiCS_Init. Since ref_model is
        only used for inference (no training), we strip MiCS-specific settings and
        fall back to standard ZeRO-3.
        """
        from copy import deepcopy
        import deepspeed as ds

        deepspeed_plugin = accelerator.state.deepspeed_plugin
        config_kwargs = deepcopy(deepspeed_plugin.deepspeed_config)

        # Remove MiCS-specific settings to fall back to standard ZeRO-3
        zero_config = config_kwargs.get("zero_optimization", {})
        zero_config.pop("mics_shard_size", None)
        zero_config.pop("mics_hierarchical_params_gather", None)

        # Set reduce_bucket_size based on hidden_size (same as trl's prepare_deepspeed)
        hidden_size = getattr(model.config, "hidden_size", None)
        if hidden_size is not None:
            config_kwargs.update({
                "zero_optimization.reduce_bucket_size": hidden_size * hidden_size,
                "zero_optimization.stage3_param_persistence_threshold": 10 * hidden_size,
                "zero_optimization.stage3_prefetch_bucket_size": int(0.9 * hidden_size * hidden_size),
            })

        # ref_model doesn't need an optimizer
        config_kwargs.pop("optimizer", None)

        model, *_ = ds.initialize(model=model, config=config_kwargs)
        model.eval()
        return model

    def _get_train_sampler(self):
        if not self.group_by_video_duration:
            return super()._get_train_sampler()

        if self.train_dataset is None:
            return None

        durations = getattr(self.train_dataset, "sample_durations", None)
        if durations is None:
            print("[duration-bucket] `sample_durations` not found on train_dataset, fallback to default sampler.")
            return super()._get_train_sampler()

        if len(durations) != len(self.train_dataset):
            print(
                "[duration-bucket] `sample_durations` length mismatch, fallback to default sampler. "
                f"len(durations)={len(durations)}, len(dataset)={len(self.train_dataset)}"
            )
            return super()._get_train_sampler()

        seed = self.args.data_seed if self.args.data_seed is not None else self.args.seed

        # IMPORTANT:
        # - num_replicas=1/rank=0 => sampler只负责排序，不做分布式切片
        # - batch_size传“全局每step样本数”有助于同step跨rank更接近
        global_step_batch = self.args.per_device_train_batch_size * max(1, self.args.world_size)

        sampler = DurationBucketDistributedSampler(
            self.train_dataset,
            durations,
            num_replicas=1,
            rank=0,
            batch_size=global_step_batch,
            shuffle=True,
            seed=seed,
            drop_last=self.args.dataloader_drop_last,
            bucket_size_multiplier=self.duration_bucket_size_multiplier,
        )

        if self.args.process_index == 0:
            print(
                "[duration-bucket] enabled(order-only, no pre-shard): "
                f"world_size={self.args.world_size}, "
                f"per_device_bs={self.args.per_device_train_batch_size}, "
                f"effective_batch_for_bucket={global_step_batch}, "
                f"bucket_size_multiplier={self.duration_bucket_size_multiplier}"
            )
        return sampler

    def _set_signature_columns_if_needed(self):
        # If `self.args.remove_unused_columns` is True, non-signature columns are removed.
        # By default, this method sets `self._signature_columns` to the model's expected inputs.
        # In GRPOTrainer, we preprocess data, so using the model's signature columns doesn't work.
        # Instead, we set them to the columns expected by the `training_step` method, hence the override.
        if self._signature_columns is None:
            self._signature_columns = ["prompt"]


    # Get the per-token log probabilities for the completions for the model and the reference model
    def _get_per_token_logps(self, model, input_ids, attention_mask, pixel_values_videos, video_grid_thw):
        logits = model(input_ids, attention_mask=attention_mask, pixel_values_videos=pixel_values_videos, video_grid_thw=video_grid_thw).logits  # (B, L, V)
        logits = logits[:, :-1, :]  # (B, L-1, V), exclude the last logit: it corresponds to the next token pred
        input_ids = input_ids[:, 1:]  # (B, L-1), exclude the first input ID since we don't have logits for it
        # Compute the log probabilities for the input tokens. Use a loop to reduce memory peak.
        per_token_logps = []
        for logits_row, input_ids_row in zip(logits, input_ids):
            log_probs = logits_row.log_softmax(dim=-1)
            token_log_prob = torch.gather(log_probs, dim=1, index=input_ids_row.unsqueeze(1)).squeeze(1)
            per_token_logps.append(token_log_prob)
            # 立刻释放局部引用
            del log_probs

        del logits  # ✅ 关键：不要把大 logits 带出函数
        return torch.stack(per_token_logps)


    # Trainer "prepares" the inputs before calling `compute_loss`. It converts to tensor and move to device.
    # Since we preprocess the data in `compute_loss`, we need to override this method to skip this step.
    def _prepare_inputs(self, inputs: dict[str, Union[torch.Tensor, Any]]) -> dict[str, Union[torch.Tensor, Any]]:
        return inputs

    def _timing_now(self) -> float:
        """Synchronized clock for GPU-inclusive timing in debug mode."""
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        return time.perf_counter()

    def _timing_reset_accumulators(self) -> None:
        self._timing_decode_preprocess = 0.0
        self._timing_generate_rollout = 0.0
        self._timing_get_logps = 0.0
        self._timing_reward_advantage = 0.0
        self._timing_compute_loss_calls = 0

    def _timing_on_step_begin(self, step: int) -> None:
        if not self.print_debug:
            return
        self._timing_step_id = step
        self._timing_step_start = self._timing_now()
        self._timing_reset_accumulators()

    def _timing_on_step_end(self, step: int) -> None:
        if not self.print_debug or self._timing_step_start is None:
            return
        step_total = self._timing_now() - self._timing_step_start
        stage_sum = (
            self._timing_decode_preprocess
            + self._timing_generate_rollout
            + self._timing_get_logps
            + self._timing_reward_advantage
        )
        backward_optimizer = max(0.0, step_total - stage_sum)
        rank = int(os.environ.get("RANK", "-1"))
        print(
            f"[time][rank {rank}][step {step}] "
            f"video decode/preprocess={self._timing_decode_preprocess:.3f}s | "
            f"generate(rollout)={self._timing_generate_rollout:.3f}s | "
            f"get_logps={self._timing_get_logps:.3f}s | "
            f"reward+advantage={self._timing_reward_advantage:.3f}s | "
            f"backward+optimizer step(ZeRO comm incl.)={backward_optimizer:.3f}s | "
            f"total={step_total:.3f}s | "
            f"compute_loss_calls={self._timing_compute_loss_calls}"
        )
        self._timing_step_start = None

    def make_conversation_video(self, example, stage=1):
        if stage == 1:
            question_template = QUESTION_TEMPLATE_STAGE1
        elif stage == 2:
            question_template = QUESTION_TEMPLATE_STAGE2
        else:
            raise ValueError(f"Invalid stage: {stage}")

        text = question_template.replace("[EVENT]", example["problem"])
        # return [
        #     {"role": "system", "content": SYSTEM_PROMPT},
        #     {"role": "user", "content": [
        #             {"type": "text", "text": text},
        #             {"type": "video", 
        #             "video": example["video_path"], 
        #             "max_pixels": 3584 * 28 * 28,
        #             "min_pixels": 200704,
        #             },
        #             {"type": "text", "text": text},
        #         ]
        #     },
        # ]   
        if self.print_debug:
            # text = "Describe the video in strict chronological order with fine-grained detail."
            print(f'video path: {example["video_path"]}')


        if self.video_first:
            return [
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": [
                        {"type": "video", 
                        "video": example["video_path"], 
                        "max_pixels": 3584 * 28 * 28, # use less 
                        "min_pixels": 200704,
                        },
                        {"type": "text", "text": text},
                    ]
                },
            ]
        else:
            if self.prompt_split:
                part1 = QUESTION_TEMPLATE_STAGE1_PART1.replace("[EVENT]", example["problem"])
                part2 = QUESTION_TEMPLATE_STAGE1_PART2
                return [
                    {"role": "system", "content": SYSTEM_PROMPT},
                    {"role": "user", "content": [
                            {"type": "text", "text": part1},
                            {"type": "video", 
                            "video": example["video_path"], 
                            "max_pixels": 3584 * 28 * 28,
                            "min_pixels": 200704,
                            },
                            {"type": "text", "text": part2},
                        ]
                    },
                ]
            else:
                return [
                    {"role": "system", "content": SYSTEM_PROMPT},
                    {"role": "user", "content": [
                            {"type": "text", "text": text},
                            {"type": "video", 
                            "video": example["video_path"], 
                            "max_pixels": 3584 * 28 * 28,
                            "min_pixels": 200704,
                            },
                        ]
                    },
                ]

    # =========================
    # [TBPTT-B MOD] Replace the whole function with this TBPTT-B version
    # =========================
    def logps_align_with_drop_video_staged(
        self,
        model,
        prompt_ids: torch.Tensor,
        prompt_mask: torch.Tensor,
        completion_ids: torch.Tensor,
        video_token_id: int,
        pad_token_id: int,
        vision_start_id: int,
        vision_end_id: int,
        summary_token_ids,
        spatial_merge_size: int,
        pixel_values_videos: torch.Tensor = None,
        video_grid_thw: torch.Tensor = None,
        second_per_grid_ts: torch.Tensor = None,
        summary_interval_frame_num=None,
        grad_stage_set=None,
        summary_grad_stage_set=None,
        suffix_token_ids=None,
        stage_gt_labels=None,
        collect_stage_yesno_for_loss: bool = False,
        rollout_gate_traces: Optional[List[Dict[str, List[Union[int, bool]]]]] = None,
    ) -> torch.Tensor:
        core = _get_core_model(model)
        device = prompt_ids.device
        B, T = completion_ids.shape
        min_candidate_stage = max(1, int(getattr(self, "min_candidate_stage", 1)))
        max_candidate_stage = max(min_candidate_stage, int(getattr(self, "max_candidate_stage", min_candidate_stage)))
        current_mode = _stage_mode_from_sets(grad_stage_set, summary_grad_stage_set)
        debug_context = f"step={int(getattr(self.state, 'global_step', -1))} mode={current_mode}"
        forced_stage_keep_maps = None if rollout_gate_traces is None else [
            _rollout_gate_trace_to_keep_map_qwen(trace) for trace in rollout_gate_traces
        ]
        _dbg(f"enter logps_align_with_drop_video_staged: B={B} T={T} mode={current_mode}")

        if summary_token_ids is not None:
            if not isinstance(summary_token_ids, torch.Tensor):
                summary_token_ids_t = torch.tensor(summary_token_ids, dtype=torch.long, device=device)
            else:
                summary_token_ids_t = summary_token_ids.to(device)
        else:
            summary_token_ids_t = None

        if B > 1:
            if not (
                torch.equal(prompt_ids, prompt_ids[0:1].expand_as(prompt_ids))
                and torch.equal(prompt_mask, prompt_mask[0:1].expand_as(prompt_mask))
            ):
                raise ValueError("[K-STAGE-TRAINER] prompt_ids/prompt_mask differ across batch; cannot share bs=1 prefill cache.")

        prompt_ids_1 = prompt_ids[:1]
        prompt_mask_1 = prompt_mask[:1]

        if isinstance(pixel_values_videos, torch.Tensor):
            pixel_values_videos = pixel_values_videos.to(device)
        if isinstance(video_grid_thw, torch.Tensor):
            video_grid_thw = video_grid_thw.to(device)
        if isinstance(second_per_grid_ts, torch.Tensor):
            second_per_grid_ts = second_per_grid_ts.to(device)

        valid_prompt_ids = prompt_ids_1[0][prompt_mask_1[0].to(torch.bool)]
        prompt_video_count = _count_video_tokens_1d(
            valid_prompt_ids,
            torch.tensor([video_token_id], dtype=torch.long, device=device),
        )
        pv_len = int(prompt_video_count) * (spatial_merge_size ** 2)
        pv_sample = pixel_values_videos[:pv_len] if isinstance(pixel_values_videos, torch.Tensor) else None
        vg_sample = video_grid_thw[:1] if isinstance(video_grid_thw, torch.Tensor) else None
        spg_sample = second_per_grid_ts[:1] if isinstance(second_per_grid_ts, torch.Tensor) else None
        _dbg(f"prompt_video_count={prompt_video_count} pv_len={pv_len}")

        first_forced_stage_keep_map = None if forced_stage_keep_maps is None or len(forced_stage_keep_maps) == 0 else forced_stage_keep_maps[0]

        # =====================================================================
        # [CHECKPOINT] Wrap prefill + merge/tail + teacher-forcing into a
        # recompute closure so that activations are freed between forward and
        # backward, saving GPU memory.  Side-effects (non-tensor / no-grad
        # metadata) are captured via a nonlocal dict on the *first* forward;
        # checkpoint's recompute pass will overwrite them, which is fine since
        # the values are deterministic.
        # =====================================================================
        _side_effects: dict = {}

        def _all_stages_recompute_fn(
            _dummy: torch.Tensor,
            prompt_ids_: torch.Tensor,
            prompt_mask_: torch.Tensor,
            completion_ids_: torch.Tensor,
        ):
            nonlocal _side_effects

            _saved_rope_deltas = getattr(core, "rope_deltas", None) if hasattr(core, "rope_deltas") else None
            old_use_cache = getattr(core.config, "use_cache", None)
            did_disable_hf_gc = False

            try:
                # --- save / restore state for nested checkpoint safety ---
                if hasattr(core, "rope_deltas"):
                    core.rope_deltas = None
                if hasattr(core, "gradient_checkpointing_disable"):
                    core.gradient_checkpointing_disable()
                    did_disable_hf_gc = True
                if old_use_cache is not None:
                    core.config.use_cache = True

                device_ = prompt_ids_.device
                B_ = int(completion_ids_.shape[0])
                T_ = int(completion_ids_.shape[1])

                prompt_ids_1_ = prompt_ids_[:1]
                prompt_mask_1_ = prompt_mask_[:1]

                # ---------- PREFILL (writing / reading) ----------
                if current_mode == "writing":
                    result = _staged_prefill_single_sample(
                        model=model,
                        full_input_ids_1=prompt_ids_1_,
                        full_attention_mask_1=prompt_mask_1_,
                        pad_token_id=pad_token_id,
                        video_token_id=video_token_id,
                        vision_start_id=vision_start_id,
                        summary_token_ids=summary_token_ids_t,
                        drop_the_summary_token=self.drop_the_summary_token,
                        spatial_merge_size=spatial_merge_size,
                        pixel_values_videos=pv_sample,
                        video_grid_thw=vg_sample,
                        second_per_grid_ts=spg_sample,
                        suffix_token_ids=suffix_token_ids,
                        enable_stage_yesno_gate=self.enable_stage_yesno_gate,
                        yes_token_id=self.stage_yes_token_id,
                        no_token_id=self.stage_no_token_id,
                        stage_gt_labels=stage_gt_labels,
                        min_candidate_stage=min_candidate_stage,
                        max_candidate_stage=max_candidate_stage,
                        enable_stage_yesno_debug=self.enable_stage_yesno_debug,
                        forced_stage_keep_map=first_forced_stage_keep_map,
                        keep_anchor_vision_tokens=self.keep_anchor_vision_tokens,
                        short_moment_only=self.short_moment_only,
                        vision_end_id=vision_end_id,
                        # Reprefill uses `forced_stage_keep_map` to replay the rollout's
                        # keep decision, so the strategy is not actually consulted here;
                        # pass it through for symmetry / future-proofing.
                        anchor_selection_strategy=self.anchor_selection_strategy,
                    )
                else:
                    result = _staged_prefill_single_sample_reading(
                        model=model,
                        full_input_ids_1=prompt_ids_1_,
                        full_attention_mask_1=prompt_mask_1_,
                        pad_token_id=pad_token_id,
                        video_token_id=video_token_id,
                        vision_start_id=vision_start_id,
                        vision_end_id=vision_end_id,
                        summary_token_ids=summary_token_ids_t,
                        drop_the_summary_token=self.drop_the_summary_token,
                        spatial_merge_size=spatial_merge_size,
                        pixel_values_videos=pv_sample,
                        video_grid_thw=vg_sample,
                        second_per_grid_ts=spg_sample,
                        suffix_token_ids=suffix_token_ids,
                        enable_stage_yesno_gate=self.enable_stage_yesno_gate,
                        yes_token_id=self.stage_yes_token_id,
                        no_token_id=self.stage_no_token_id,
                        stage_gt_labels=stage_gt_labels,
                        enable_stage_gate_sampling=self.enable_stage_gate_sampling,
                        stage_gate_sample_temperature=self.stage_gate_sample_temperature,
                        min_candidate_stage=min_candidate_stage,
                        max_candidate_stage=max_candidate_stage,
                        enable_stage_yesno_debug=self.enable_stage_yesno_debug,
                        debug_context=debug_context,
                        forced_stage_keep_map=first_forced_stage_keep_map,
                        keep_anchor_vision_tokens=self.keep_anchor_vision_tokens,
                        short_moment_only=self.short_moment_only,
                    )

                _dbg(
                    f"prefill result ({current_mode}): final_prompt_len={result.final_input_ids.shape[1]} "
                    f"max_pos_so_far={result.max_pos_so_far} stage_segments={[(seg.stage_idx, int(seg.kept_ids.numel())) for seg in result.stage_segments]}"
                )

                # ---------- collect side-effects (no-grad metadata) ----------
                _fskm = forced_stage_keep_maps
                if _fskm is None:
                    _fskm = [None] * B_
                elif len(_fskm) == 1 and B_ > 1:
                    _fskm = _fskm * B_

                stage_action_ids, stage_action_valid_mask = _build_stage_action_tensors_from_rollout_traces(
                    rollout_gate_traces=rollout_gate_traces,
                    stage_indices=result.stage_yesno_stage_indices,
                    expected_rollout_count=B_,
                    device=device_,
                )

                _side_effects['stage_action_ids'] = stage_action_ids
                _side_effects['stage_action_valid_mask'] = stage_action_valid_mask
                _side_effects['stage_suffix_full_logits'] = result.stage_suffix_full_logits

                # stage_yesno_logits (needs grad for anchor RL loss)
                # NOTE: use .float() instead of .to(dtype=torch.float32) to guarantee grad_fn is preserved.
                # .to(device=, dtype=) can silently detach under certain AMP / DeepSpeed contexts.
                stage_yesno_logits_out = (
                    result.stage_yesno_logits.to(device=device_).float()
                    if isinstance(result.stage_yesno_logits, torch.Tensor)
                    else torch.empty((0, 2), dtype=torch.float32, device=device_)
                )
                # stage_yesno_labels / stage_indices / keep_mask (no grad, but return as float for checkpoint compat)
                stage_yesno_labels_out = (
                    result.stage_yesno_labels.to(device=device_, dtype=torch.float32)
                    if isinstance(result.stage_yesno_labels, torch.Tensor)
                    else torch.empty((0,), dtype=torch.float32, device=device_)
                )
                stage_yesno_stage_indices_out = (
                    result.stage_yesno_stage_indices.to(device=device_, dtype=torch.float32)
                    if isinstance(result.stage_yesno_stage_indices, torch.Tensor)
                    else torch.empty((0,), dtype=torch.float32, device=device_)
                )
                stage_yesno_keep_mask_out = (
                    result.stage_yesno_keep_mask.to(device=device_, dtype=torch.float32)
                    if isinstance(result.stage_yesno_keep_mask, torch.Tensor)
                    else torch.empty((0,), dtype=torch.float32, device=device_)
                )
                # entropy
                stage_yes_probs_for_rl = torch.softmax(stage_yesno_logits_out[:, 0], dim=0) if stage_yesno_logits_out.size(0) > 0 else torch.empty((0,), dtype=torch.float32, device=device_)
                stage_entropy_out = -(stage_yes_probs_for_rl * torch.log(stage_yes_probs_for_rl.clamp_min(1e-12))).sum().view(1) if stage_yes_probs_for_rl.numel() > 0 else torch.zeros((1,), dtype=torch.float32, device=device_)

                _dbg_yesno_diag(
                    self.enable_stage_yesno_debug,
                    f"{debug_context} prefill-summary final_prompt_len={int(result.final_input_ids.shape[1])} final_visible={int(result.final_attention_mask.sum().item())} stage_segments={[(seg.stage_idx, int(seg.kept_ids.numel())) for seg in result.stage_segments]} stage_yesno_shape={tuple(stage_yesno_logits_out.shape)} stage_yesno_labels={stage_yesno_labels_out.tolist()} stage_yesno_keep={stage_yesno_keep_mask_out.tolist()} collect_for_loss={collect_stage_yesno_for_loss} rollout_gate_reused={rollout_gate_traces is not None} rollout_trace_count={0 if rollout_gate_traces is None else len(rollout_gate_traces)} gate_action_valid_count={int(stage_action_valid_mask.sum().item())}",
                )

                # ---------- tail forward with gated visibility mask (no merge/rebuild) ----------
                pre_tail_len = result.pre_tail_seq_len
                anchor_vision_len_tf = int(getattr(result, 'anchor_vision_len', 0))
                original_pre_tail_len_tf = pre_tail_len - anchor_vision_len_tf
                total_final_len = int(result.final_input_ids.shape[1])
                tail_len = total_final_len - pre_tail_len

                if tail_len > 0:
                    # 有 tail: 从 result.final_cache 截取 pre-tail 部分，expand 到 batch
                    pre_tail_cache = _truncate_cache_to_len(result.final_cache, pre_tail_len)
                    expanded_cache = expand_dynamic_cache_batch(pre_tail_cache, B_)

                    tail_ids = result.final_input_ids[0, -tail_len:]

                    # 构建 batch visibility mask (每个 batch item 用不同 gate 决策)
                    prefix_vis_batch = _build_gated_prefix_visibility_mask_batch_qwen(
                        result.stage_segments, original_pre_tail_len_tf, device_, _fskm)
                    # 追加 anchor vision 的 visibility (全 1)
                    if anchor_vision_len_tf > 0:
                        anchor_vis_batch = torch.ones((B_, anchor_vision_len_tf), dtype=torch.long, device=device_)
                        prefix_vis_batch = torch.cat([prefix_vis_batch, anchor_vis_batch], dim=1)
                    tail_attn = torch.ones((B_, tail_len), dtype=torch.long, device=device_)
                    full_attn = torch.cat([prefix_vis_batch, tail_attn], dim=1)

                    # 计算 tail position
                    prefix_pos_end = -1
                    for seg in result.stage_segments:
                        if seg.kept_positions.numel() > 0:
                            prefix_pos_end = max(prefix_pos_end, int(seg.kept_positions[0, -1].item()))
                    tail_pos, _ = _compute_body_positions_single_stage(
                        body_ids=tail_ids,
                        stage_video_count=0,
                        base_offset=prefix_pos_end + 1,
                        video_grid_thw_single=vg_sample,
                        second_per_grid_ts_single=None,
                        video_token_id=video_token_id,
                        spatial_merge_size=spatial_merge_size,
                    )

                    cache_position = torch.arange(pre_tail_len, pre_tail_len + tail_len, device=device_, dtype=torch.long)
                    outputs_tail = model(
                        input_ids=tail_ids.unsqueeze(0).expand(B_, -1),
                        attention_mask=full_attn,
                        past_key_values=expanded_cache,
                        position_ids=tail_pos.unsqueeze(1).expand(-1, B_, -1),
                        cache_position=cache_position,
                        use_cache=True,
                        return_dict=True,
                        **_build_dummy_pv_for_zero3(core, spatial_merge_size, device_),
                    )
                    final_cache = expanded_cache  # DynamicCache 被 model forward 原地更新
                    final_input_ids_ = result.final_input_ids.expand(B_, -1).clone()
                    final_attention_mask_ = full_attn
                    next_logits = outputs_tail.logits[:, -1, :]
                else:
                    # No tail: 直接用 result
                    final_cache = expand_dynamic_cache_batch(result.final_cache, B_)
                    final_input_ids_ = result.final_input_ids.expand(B_, -1).clone()
                    prefix_vis_batch = _build_gated_prefix_visibility_mask_batch_qwen(
                        result.stage_segments, original_pre_tail_len_tf, device_, _fskm)
                    # 追加 anchor vision 的 visibility (全 1)
                    if anchor_vision_len_tf > 0:
                        anchor_vis_batch = torch.ones((B_, anchor_vision_len_tf), dtype=torch.long, device=device_)
                        prefix_vis_batch = torch.cat([prefix_vis_batch, anchor_vis_batch], dim=1)
                    final_attention_mask_ = prefix_vis_batch
                    next_logits = result.next_logits.float()
                    if next_logits.size(0) == 1 and B_ > 1:
                        next_logits = next_logits.expand(B_, -1)

                # ---------- rope deltas + logp0 ----------
                prompt_len_padded = int(final_input_ids_.shape[1])
                rope_deltas_1_ = torch.tensor(
                    [[int(result.max_pos_so_far) + 1 - prompt_len_padded]], dtype=torch.long, device=device_
                )
                past_B_ = final_cache
                attn_prompt_B_ = final_attention_mask_
                rope_deltas_B_ = rope_deltas_1_.repeat(B_, 1)

                logits0_f = next_logits.float()
                if logits0_f.size(0) == 1 and B_ > 1:
                    logits0_f = logits0_f.expand(B_, -1)
                logp0 = (
                    torch.gather(logits0_f, 1, completion_ids_[:, 0:1]).squeeze(1)
                    - torch.logsumexp(logits0_f, dim=-1)
                )
                _dbg(f"logp0 computed: shape={tuple(logp0.shape)}")

                dummy_pv_kw_ = _build_dummy_pv_for_zero3(
                    core,
                    spatial_merge_size,
                    device_,
                    dtype=pixel_values_videos.dtype if isinstance(pixel_values_videos, torch.Tensor) else torch.bfloat16,
                )

                # ---------- teacher-forcing decode forward ----------
                if hasattr(core, "rope_deltas"):
                    core.rope_deltas = rope_deltas_B_

                if T_ == 1:
                    inp_dummy_ = completion_ids_[:, :1]
                    attn2_dummy_ = torch.cat(
                        [attn_prompt_B_, torch.ones((B_, 1), device=device_, dtype=attn_prompt_B_.dtype)],
                        dim=1,
                    )
                    cache_pos_dummy_ = torch.arange(prompt_len_padded, prompt_len_padded + 1, device=device_, dtype=torch.long)
                    _dbg(f"T==1 path: cache_pos_dummy={cache_pos_dummy_.tolist()}")
                    _ = model(
                        input_ids=inp_dummy_,
                        attention_mask=attn2_dummy_,
                        past_key_values=past_B_,
                        use_cache=False,
                        return_dict=True,
                        cache_position=cache_pos_dummy_,
                        rope_deltas=rope_deltas_B_,
                        **dummy_pv_kw_,
                    )
                    per_token_logps_ = logp0[:, None]
                    return (per_token_logps_, stage_yesno_logits_out, stage_yesno_labels_out, stage_yesno_stage_indices_out, stage_yesno_keep_mask_out, stage_entropy_out)

                inp_ = completion_ids_[:, :-1]
                attn2_ = torch.cat(
                    [attn_prompt_B_, torch.ones((B_, T_ - 1), device=device_, dtype=attn_prompt_B_.dtype)],
                    dim=1,
                )
                cache_pos_ = torch.arange(prompt_len_padded, prompt_len_padded + (T_ - 1), device=device_, dtype=torch.long)
                _dbg(
                    f"teacher-forcing path: inp_shape={tuple(inp_.shape)} attn2_shape={tuple(attn2_.shape)} "
                    f"cache_pos_range=({int(cache_pos_[0].item())},{int(cache_pos_[-1].item())})"
                )

                out2_ = model(
                    input_ids=inp_,
                    attention_mask=attn2_,
                    past_key_values=past_B_,
                    use_cache=False,
                    return_dict=True,
                    cache_position=cache_pos_,
                    rope_deltas=rope_deltas_B_,
                    **dummy_pv_kw_,
                )
                logits_ = out2_.logits
                targets_ = completion_ids_[:, 1:]
                logps_rest_ = gather_token_logps_no_logsoftmax(logits_, targets_, chunk_t=4)
                _dbg(f"teacher-forcing logits shape={tuple(logits_.shape)} logps_rest shape={tuple(logps_rest_.shape)}")
                per_token_logps_ = torch.cat([logp0[:, None], logps_rest_], dim=1)

                return (per_token_logps_, stage_yesno_logits_out, stage_yesno_labels_out, stage_yesno_stage_indices_out, stage_yesno_keep_mask_out, stage_entropy_out)

            finally:
                if hasattr(core, "rope_deltas"):
                    core.rope_deltas = _saved_rope_deltas
                if old_use_cache is not None:
                    core.config.use_cache = old_use_cache
                if did_disable_hf_gc and hasattr(core, "gradient_checkpointing_enable"):
                    core.gradient_checkpointing_enable()

        # =========================
        # checkpoint call
        # =========================
        if not torch.is_grad_enabled():
            dummy = torch.ones((), device=device, dtype=torch.float32)
            result_tuple = _all_stages_recompute_fn(dummy, prompt_ids, prompt_mask, completion_ids)
        else:
            dummy = torch.ones((), device=device, dtype=torch.float32, requires_grad=True)
            result_tuple = checkpoint(
                _all_stages_recompute_fn,
                dummy,
                prompt_ids,
                prompt_mask,
                completion_ids,
                use_reentrant=True,
                preserve_rng_state=True,
            )

        # =========================
        # unpack return values
        # =========================
        per_token_logps = result_tuple[0]
        stage_yesno_logits_ckpt = result_tuple[1]
        stage_yesno_labels_ckpt = result_tuple[2]
        stage_yesno_stage_indices_ckpt = result_tuple[3]
        stage_yesno_keep_mask_ckpt = result_tuple[4]
        stage_entropy_ckpt = result_tuple[5]

        # assign self._latest_xxx for downstream loss computation
        self._latest_stage_yesno_logits = stage_yesno_logits_ckpt
        # Gradient diagnostic: check right after assignment
        if torch.is_grad_enabled():
            _ckpt_step = int(getattr(self.state, "global_step", -1))
            _ckpt_rank = torch.distributed.get_rank() if torch.distributed.is_initialized() else 0
            if _ckpt_step <= 3 and _ckpt_rank == 0:
                print(
                    f"[train-guard][rank {_ckpt_rank}][step {_ckpt_step}] "
                    f"[CKPT-ASSIGN] stage_yesno_logits_ckpt.requires_grad={stage_yesno_logits_ckpt.requires_grad} "
                    f"stage_yesno_logits_ckpt.grad_fn={stage_yesno_logits_ckpt.grad_fn} "
                    f"per_token_logps.requires_grad={per_token_logps.requires_grad} "
                    f"per_token_logps.grad_fn={per_token_logps.grad_fn}",
                    flush=True,
                )
        self._latest_stage_yesno_labels = stage_yesno_labels_ckpt
        self._latest_stage_yesno_stage_indices = stage_yesno_stage_indices_ckpt.to(torch.long) if stage_yesno_stage_indices_ckpt.numel() > 0 else stage_yesno_stage_indices_ckpt
        self._latest_stage_yesno_keep_mask = stage_yesno_keep_mask_ckpt.to(torch.bool) if stage_yesno_keep_mask_ckpt.numel() > 0 else stage_yesno_keep_mask_ckpt
        self._latest_stage_yesno_actions = _side_effects.get('stage_action_ids', None)
        self._latest_stage_yesno_action_valid_mask = _side_effects.get('stage_action_valid_mask', None)
        self._latest_stage_yesno_entropy = stage_entropy_ckpt
        self._latest_stage_suffix_full_logits = _side_effects.get('stage_suffix_full_logits', None)

        return per_token_logps


    def compute_loss(self, model, inputs, return_outputs=False, num_items_in_batch=None):

        def pad_and_cat(t1, t2, dim=0):
            max_col = max(t1.size(1), t2.size(1))
            
            padded_t1 = F.pad(t1, (0, max_col - t1.size(1)), value=self.processing_class.pad_token_id)  
            padded_t2 = F.pad(t2, (0, max_col - t2.size(1)), value=self.processing_class.pad_token_id)  
            
    
            return torch.cat((padded_t1, padded_t2), dim=dim)


        def transform_rewards(rewards, iou = 0.8):
            high_mask = rewards >= iou
            low_mask = rewards < iou
            transformed = torch.zeros_like(rewards)
            
            transformed[high_mask] = iou + torch.log((rewards[high_mask] - iou) + 1) * 0.01

            alpha = 1.0  
            base_value = torch.tensor(iou, dtype=rewards.dtype, device=rewards.device)
            diff = base_value - rewards[low_mask]
            transformed[low_mask] = base_value - (torch.exp(alpha * diff) - 1) / (torch.exp(torch.tensor(alpha, dtype=rewards.dtype, device=rewards.device)) - 1)

            return transformed

        def compute_group_advantages(
            reward_tensor: torch.Tensor,
            group_size: int,
            valid_mask: Optional[torch.Tensor] = None,
        ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
            grouped_rewards = reward_tensor.view(-1, group_size)
            if valid_mask is None:
                grouped_mean = grouped_rewards.mean(dim=1, keepdim=True)
                grouped_std = grouped_rewards.std(dim=1, keepdim=True, unbiased=False)
                grouped_adv = (grouped_rewards - grouped_mean) / (grouped_std + 1e-4)
                return (
                    torch.nan_to_num(grouped_adv.reshape(-1), nan=0.0, posinf=0.0, neginf=0.0),
                    grouped_mean.expand_as(grouped_rewards).reshape(-1),
                    grouped_std.expand_as(grouped_rewards).reshape(-1),
                )

            grouped_valid = valid_mask.view(-1, group_size)
            grouped_mean = torch.zeros_like(grouped_rewards)
            grouped_std = torch.zeros_like(grouped_rewards)
            grouped_adv = torch.zeros_like(grouped_rewards)
            for row_idx in range(grouped_rewards.size(0)):
                row_valid = grouped_valid[row_idx]
                if bool(row_valid.any()):
                    valid_rewards = grouped_rewards[row_idx][row_valid]
                    mean_val = valid_rewards.mean()
                    std_val = valid_rewards.std(unbiased=False)
                    grouped_mean[row_idx][row_valid] = mean_val
                    grouped_std[row_idx][row_valid] = std_val
                    grouped_adv[row_idx][row_valid] = (valid_rewards - mean_val) / (std_val + 1e-4)
            return (
                torch.nan_to_num(grouped_adv.reshape(-1), nan=0.0, posinf=0.0, neginf=0.0),
                grouped_mean.reshape(-1),
                grouped_std.reshape(-1),
            )

        def entropy_from_logits(logits: torch.Tensor):
            """Calculate entropy from logits."""
            pd = torch.nn.functional.softmax(logits, dim=-1)
            entropy = torch.logsumexp(logits, dim=-1) - torch.sum(pd * logits, dim=-1)
            return entropy

        def _guard_log(msg: str):
            print(f"[train-guard][rank {rank}][step {step}] {msg}")

        def _zero_like_train_loss() -> torch.Tensor:
            """Return a zero loss tensor that still keeps autograd graph valid."""
            for p in model.parameters():
                if p.requires_grad:
                    return p.float().sum() * 0.0
            return torch.zeros((), dtype=torch.float32, device=self.accelerator.device, requires_grad=True)




        if return_outputs:
            raise ValueError("The GRPOTrainer does not support returning outputs")

        self._latest_stage_yesno_logits = None
        self._latest_stage_yesno_labels = None
        self._latest_stage_yesno_stage_indices = None
        self._latest_stage_yesno_keep_mask = None
        self._latest_stage_yesno_actions = None
        self._latest_stage_yesno_action_valid_mask = None
        self._latest_stage_yesno_entropy = None
        self._latest_stage_suffix_full_logits = None

        timing_enabled = bool(self.print_debug)
        if timing_enabled:
            t_decode_preprocess_start = self._timing_now()

        rank = torch.distributed.get_rank() if torch.distributed.is_initialized() else 0
        step = int(getattr(self.state, "global_step", 0))


        # # oom debug
        # if step == 3000:
        #     if rank == 0:
        #         print(f"[skip] step {step} == 3000, doing dummy forward")
        #     # 构造最小输入：1 token 文本 + dummy vision（让 vision encoder 也参与）
        #     core = _get_core_model(model)
        #     device_ = self.accelerator.device
        #     dummy_ids = torch.tensor([[0, 0]], dtype=torch.long, device=device_)        # [1, 2]
        #     dummy_mask = torch.ones_like(dummy_ids)
        #     # dummy vision input，让 vision encoder 的参数也进入计算图
        #     dummy_pv_kw = _build_dummy_pv_for_zero3(
        #         core, spatial_merge_size=2, device=device_, dtype=torch.bfloat16,
        #     )
        #     out = model(
        #         input_ids=dummy_ids,
        #         attention_mask=dummy_mask,
        #         **dummy_pv_kw,
        #     )
        #     # 取 logits 算一个零 loss，所有参数都在图里
        #     loss = out.logits.sum() * 0.0
        #     return loss



        # =========== AUTO TASK DETERMINATION (writing / reading) ===========
        # 根据 GT moment 长度自动判断模式:
        #   gt_moment_sec <= writing_max_frame -> writing (保留视觉 token 梯度)
        #   writing_max_frame < gt_moment_sec <= reading_max_frame -> reading (仅 summary 梯度)
        #   gt_moment_sec > reading_max_frame -> 废弃样本 (skip_supervision=True)
        # 使用 all-reduce MAX 跨所有 rank 同步, 确保分布式一致性.

        # 计算当前样本的 GT moment 长度 (秒)
        _sol_for_task = inputs[0]["solution"]
        if isinstance(_sol_for_task, list) and len(_sol_for_task) > 0 and isinstance(_sol_for_task[0], (list, tuple)):
            _gt_moment_sec = float(max(s[1] for s in _sol_for_task)) - float(min(s[0] for s in _sol_for_task))
        else:
            _gt_moment_sec = float(_sol_for_task[1]) - float(_sol_for_task[0])
        _gt_moment_sec = max(0.0, _gt_moment_sec)

        # 全局同步: 取所有 rank 的最大 GT moment
        global_max_gt_moment_sec = _dist_max_float(_gt_moment_sec, self.accelerator.device)

        # 自动模式判断
        force_skip = False
        if global_max_gt_moment_sec > self.reading_max_frame:
            # GT moment 过长, 废弃样本, 走 writing 路径但 skip_supervision=True
            current_task = "writing"
            force_skip = True
        elif global_max_gt_moment_sec > self.writing_max_frame:
            # GT moment 较长, 自动切换为 reading 模式
            current_task = "reading"
        else:
            # GT moment 较短, writing 模式
            current_task = "writing"

        # 如果 force_skip, 设置所有样本的 skip_supervision=True
        if force_skip:
            for ex in inputs:
                ex["skip_supervision"] = True


        # 预处理 inputs, 构造curiculum learning 的 inputs
        # Curriculum: crop each sample to a GT-containing window and remap labels.
        if self.enable_window_curriculum:
            step_i = int(getattr(self.state, "global_step", 0))
            epoch_i = float(getattr(self.state, "epoch", 0.0) or 0.0)

            if current_task == "writing":
                # ---- WRITING: 截取 writing_min_frame*2 ~ writing_max_frame*2 随机帧的窗口（仍需包含 GT）----

                _writing_target_frames = random.randint(self.writing_min_frame*2, self.writing_max_frame*2)

                for ex in inputs:
                    # 复用已有的辅助函数进行裁剪
                    video_inputs_ex = ex.get("video_inputs", None)
                    if video_inputs_ex is None or len(video_inputs_ex) == 0:
                        continue
                    video_tensor = video_inputs_ex[0]
                    if not isinstance(video_tensor, torch.Tensor):
                        continue

                    video_kwargs = ex.get("video_kwargs", {}) or {}
                    fps_val = video_kwargs.get("fps", [2.0])
                    if isinstance(fps_val, (list, tuple)):
                        fps = float(fps_val[0]) if len(fps_val) > 0 else 2.0
                    else:
                        fps = float(fps_val)

                    num_frames = int(video_tensor.size(0))
                    duration = float(ex.get("durations", 0.0))
                    # Support multi-span solution (e.g. QVHighlights)
                    _sol = ex["solution"]
                    if isinstance(_sol, list) and len(_sol) > 0 and isinstance(_sol[0], (list, tuple)):
                        gt_start = float(min(s[0] for s in _sol))
                        gt_end = float(max(s[1] for s in _sol))
                    else:
                        gt_start, gt_end = float(_sol[0]), float(_sol[1])
                    gt_start_idx = int(max(0, min(num_frames - 1, torch.floor(torch.tensor(gt_start * fps)).item())))
                    gt_end_idx = int(max(gt_start_idx + 1, min(num_frames, torch.ceil(torch.tensor(gt_end * fps)).item())))

                    win_start, win_end = _sample_window_containing_gt_frames(
                        num_frames=num_frames,
                        gt_start_idx=gt_start_idx,
                        gt_end_idx=gt_end_idx,
                        target_window_frames=_writing_target_frames,
                    )
                    sampled_window_time = int(win_end - win_start)
                    skip_supervision = ex.get("skip_supervision", False) or (
                        int(_writing_target_frames) > 0 and sampled_window_time > int(_writing_target_frames)
                    )
                    if skip_supervision and not force_skip:
                        # If sampled window is too large, force a fixed-length crop so this sample keeps stable compute cost.
                        fixed_window = min(num_frames, max(1, int(_writing_target_frames)))
                        gt_center_idx = int(round(0.5 * (gt_start_idx + gt_end_idx)))
                        win_start = max(0, min(gt_center_idx - fixed_window // 2, num_frames - fixed_window))
                        win_end = win_start + fixed_window


                    if win_start <= 0 and win_end >= num_frames:
                        # 无需裁剪
                        ex["skip_supervision"] = bool(skip_supervision)
                        if self.use_origin_time:
                            ex["time_offset"] = 0.0
                        self._metrics["curriculum/window_target_frames"].append(float(_writing_target_frames))
                        self._metrics["curriculum/window_actual_frames"].append(float(num_frames))
                        self._metrics["curriculum/window_target_sec"].append(float(_writing_target_frames / max(fps, 1e-6)))
                        self._metrics["curriculum/window_actual_sec"].append(float(num_frames / max(fps, 1e-6)))
                        self._metrics["curriculum/gt_pos_ratio"].append(float((gt_start + gt_end) * 0.5 / max(duration, 1e-6)))
                        self._metrics["curriculum/skip_supervision"].append(float(1.0 if skip_supervision else 0.0))
                        continue

                    cropped, real_s, real_e = _crop_video_tensor_by_frames(video_tensor, win_start, win_end)
                    if cropped is None:
                        continue

                    real_start_sec = float(real_s) / max(fps, 1e-6)
                    real_end_sec = float(real_e) / max(fps, 1e-6)
                    new_duration = max(1e-6, real_end_sec - real_start_sec)

                    if self.use_origin_time:
                        ex["video_inputs"] = [cropped]
                        ex["durations"] = float(new_duration)
                        ex["time_offset"] = float(real_start_sec)
                        ex["skip_supervision"] = bool(skip_supervision)
                    else:
                        _sol = ex["solution"]
                        _is_multi = isinstance(_sol, list) and len(_sol) > 0 and isinstance(_sol[0], (list, tuple))
                        if _is_multi:
                            new_spans = []
                            for seg in _sol:
                                ns = max(0.0, min(new_duration, float(seg[0]) - real_start_sec))
                                ne = max(0.0, min(new_duration, float(seg[1]) - real_start_sec))
                                if ne < ns:
                                    ns, ne = ne, ns
                                if ne > ns:
                                    new_spans.append([ns, ne])
                            if not new_spans:
                                new_spans = [[0.0, 1e-3]]
                            ex["solution"] = new_spans
                        else:
                            new_gt_start = max(0.0, min(new_duration, gt_start - real_start_sec))
                            new_gt_end = max(0.0, min(new_duration, gt_end - real_start_sec))
                            if new_gt_end < new_gt_start:
                                new_gt_start, new_gt_end = new_gt_end, new_gt_start
                            if skip_supervision:
                                gt_point = 0.5 * (new_gt_start + new_gt_end)
                                new_gt_start = float(max(0.0, min(new_duration, gt_point)))
                                new_gt_end = float(new_gt_start)
                            elif new_gt_end <= new_gt_start:
                                new_gt_end = min(new_duration, new_gt_start + 1e-3)
                            ex["solution"] = (float(new_gt_start), float(new_gt_end))
                        ex["video_inputs"] = [cropped]
                        ex["durations"] = float(new_duration)
                        ex["skip_supervision"] = bool(skip_supervision)

                    self._metrics["curriculum/window_target_frames"].append(float(_writing_target_frames))
                    self._metrics["curriculum/window_actual_frames"].append(float(real_e - real_s))
                    self._metrics["curriculum/window_target_sec"].append(float(_writing_target_frames / max(fps, 1e-6)))
                    self._metrics["curriculum/window_actual_sec"].append(float(new_duration))
                    gt_center = 0.5 * (gt_start + gt_end)
                    self._metrics["curriculum/gt_pos_ratio"].append(float(gt_center / max(duration, 1e-6)))
                    self._metrics["curriculum/skip_supervision"].append(float(1.0 if skip_supervision else 0.0))
            else:
                # ---- AUTO-READING: 使用全局最大 GT moment 的 2-3 倍作为裁剪窗口 ----
                # Broadcast 裁剪目标帧数 from rank 0 以保证全局一致
                if torch.distributed.is_available() and torch.distributed.is_initialized():
                    _rf_t = torch.tensor([0.0], device=self.accelerator.device, dtype=torch.float64)
                    if torch.distributed.get_rank() == 0:
                        _rf_t[0] = random.uniform(global_max_gt_moment_sec * 2, global_max_gt_moment_sec * 3)
                    torch.distributed.broadcast(_rf_t, src=0)
                    _reading_target_sec = float(_rf_t.item())
                else:
                    _reading_target_sec = random.uniform(global_max_gt_moment_sec * 2, global_max_gt_moment_sec * 3)

                for ex in inputs:
                    video_inputs_ex = ex.get("video_inputs", None)
                    if video_inputs_ex is None or len(video_inputs_ex) == 0:
                        continue
                    video_tensor = video_inputs_ex[0]
                    if not isinstance(video_tensor, torch.Tensor):
                        continue

                    video_kwargs = ex.get("video_kwargs", {}) or {}
                    fps_val = video_kwargs.get("fps", [2.0])
                    if isinstance(fps_val, (list, tuple)):
                        fps = float(fps_val[0]) if len(fps_val) > 0 else 2.0
                    else:
                        fps = float(fps_val)

                    _reading_target_frames = int(_reading_target_sec * fps)
                    num_frames = int(video_tensor.size(0))
                    duration = float(ex.get("durations", 0.0))
                    _sol = ex["solution"]
                    if isinstance(_sol, list) and len(_sol) > 0 and isinstance(_sol[0], (list, tuple)):
                        gt_start = float(min(s[0] for s in _sol))
                        gt_end = float(max(s[1] for s in _sol))
                    else:
                        gt_start, gt_end = float(_sol[0]), float(_sol[1])
                    gt_start_idx = int(max(0, min(num_frames - 1, torch.floor(torch.tensor(gt_start * fps)).item())))
                    gt_end_idx = int(max(gt_start_idx + 1, min(num_frames, torch.ceil(torch.tensor(gt_end * fps)).item())))

                    win_start, win_end = _sample_window_containing_gt_frames(
                        num_frames=num_frames,
                        gt_start_idx=gt_start_idx,
                        gt_end_idx=gt_end_idx,
                        target_window_frames=_reading_target_frames,
                    )
                    sampled_window_time = int(win_end - win_start)
                    skip_supervision = (
                        int(_reading_target_frames) > 0 and sampled_window_time > int(_reading_target_frames)
                    )
                    if skip_supervision:
                        fixed_window = min(num_frames, max(1, int(_reading_target_frames)))
                        gt_center_idx = int(round(0.5 * (gt_start_idx + gt_end_idx)))
                        win_start = max(0, min(gt_center_idx - fixed_window // 2, num_frames - fixed_window))
                        win_end = win_start + fixed_window

                    if win_start <= 0 and win_end >= num_frames:
                        ex["skip_supervision"] = bool(skip_supervision)
                        if self.use_origin_time:
                            ex["time_offset"] = 0.0
                        self._metrics["curriculum/window_target_frames"].append(float(_reading_target_frames))
                        self._metrics["curriculum/window_actual_frames"].append(float(num_frames))
                        self._metrics["curriculum/window_target_sec"].append(float(_reading_target_sec))
                        self._metrics["curriculum/window_actual_sec"].append(float(num_frames / max(fps, 1e-6)))
                        self._metrics["curriculum/gt_pos_ratio"].append(float((gt_start + gt_end) * 0.5 / max(duration, 1e-6)))
                        self._metrics["curriculum/skip_supervision"].append(float(1.0 if skip_supervision else 0.0))
                        continue

                    cropped, real_s, real_e = _crop_video_tensor_by_frames(video_tensor, win_start, win_end)
                    if cropped is None:
                        continue

                    real_start_sec = float(real_s) / max(fps, 1e-6)
                    real_end_sec = float(real_e) / max(fps, 1e-6)
                    new_duration = max(1e-6, real_end_sec - real_start_sec)

                    if self.use_origin_time:
                        ex["video_inputs"] = [cropped]
                        ex["durations"] = float(new_duration)
                        ex["time_offset"] = float(real_start_sec)
                        ex["skip_supervision"] = bool(skip_supervision)
                    else:
                        _sol = ex["solution"]
                        _is_multi = isinstance(_sol, list) and len(_sol) > 0 and isinstance(_sol[0], (list, tuple))
                        if _is_multi:
                            new_spans = []
                            for seg in _sol:
                                ns = max(0.0, min(new_duration, float(seg[0]) - real_start_sec))
                                ne = max(0.0, min(new_duration, float(seg[1]) - real_start_sec))
                                if ne < ns:
                                    ns, ne = ne, ns
                                if ne > ns:
                                    new_spans.append([ns, ne])
                            if not new_spans:
                                new_spans = [[0.0, 1e-3]]
                            ex["solution"] = new_spans
                        else:
                            new_gt_start = max(0.0, min(new_duration, gt_start - real_start_sec))
                            new_gt_end = max(0.0, min(new_duration, gt_end - real_start_sec))
                            if new_gt_end < new_gt_start:
                                new_gt_start, new_gt_end = new_gt_end, new_gt_start
                            if skip_supervision:
                                gt_point = 0.5 * (new_gt_start + new_gt_end)
                                new_gt_start = float(max(0.0, min(new_duration, gt_point)))
                                new_gt_end = float(new_gt_start)
                            elif new_gt_end <= new_gt_start:
                                new_gt_end = min(new_duration, new_gt_start + 1e-3)
                            ex["solution"] = (float(new_gt_start), float(new_gt_end))
                        ex["video_inputs"] = [cropped]
                        ex["durations"] = float(new_duration)
                        ex["skip_supervision"] = bool(skip_supervision)

                    self._metrics["curriculum/window_target_frames"].append(float(_reading_target_frames))
                    self._metrics["curriculum/window_actual_frames"].append(float(real_e - real_s))
                    self._metrics["curriculum/window_target_sec"].append(float(_reading_target_sec))
                    self._metrics["curriculum/window_actual_sec"].append(float(new_duration))
                    gt_center = 0.5 * (gt_start + gt_end)
                    self._metrics["curriculum/gt_pos_ratio"].append(float(gt_center / max(duration, 1e-6)))
                    self._metrics["curriculum/skip_supervision"].append(float(1.0 if skip_supervision else 0.0))


        prompts = [self.make_conversation_video(example, stage=self.stage) for example in inputs]
        
        # print(prompts)
        prompts_text = [self.processing_class.apply_chat_template(prompt, tokenize=False, add_generation_prompt=True) for prompt in prompts] #[text] one element
        video_inputs = [x["video_inputs"] for x in inputs]
        fps_inputs = [x["video_kwargs"]["fps"] for x in inputs]

        # only support bs==1
        video_inputs = video_inputs[0]
        fps_inputs = fps_inputs[0]
        image_inputs = None

    
        
        if self.summary_text == 'baseline':
            summary_text = prompts_text[0].split('<|vision_end|>')[-1]
        elif self.summary_text == 'instruction':
            # Collect all text items; when prompt_split=True there are two text items,
            # use the first one (event description) as the instruction for summary.
            text_items = [item['text'] for item in prompts[0][-1]['content'] if item['type'] == 'text']
            instruction = text_items[0] if text_items else ""
            # summary_text = instruction 
            summary_text = instruction.split('\n')[0] # 只取第一行作为summary text， 因为最后一行是输出格式说明, 这样可以节省token数量
        elif self.summary_text == 'timestamp':
            summary_text = 'timestamp'
        else:
            summary_text = self.summary_text
        
    

        # 对 summary text 的长度进行限制
        MAX_SUMMARY_CHARS = 200  # 字符级截断，大约控制 token 数在 50-80 之间

        if summary_text is not None and summary_text != 'timestamp':
            if len(summary_text) > MAX_SUMMARY_CHARS:
                summary_text = summary_text[:MAX_SUMMARY_CHARS]



        if self.instruction_prefix:
            for item in prompts[0][-1]['content']:
                if item['type'] == 'text':
                    instruction = item['text']
            prefix_text = instruction 
        else:
            prefix_text = None


        # if self.print_debug:
        #     # print(f'instruction: {instruction}')

        # if self.summary_num == -1:
        #     summary_num = random.randint(1, 3)
        # else:
        #     summary_num = self.summary_num


        video_frame_num = int(video_inputs[0].shape[0] // 2)
        global_max_video_frame_num = _dist_max_int(video_frame_num, self.accelerator.device)

        # =========== TASK CORRECTION: if global_max < 42 frames, force writing ===========
        if global_max_video_frame_num <= self.writing_max_frame:
            current_task = "writing"

        # Record task type metric (writing=0, reading=1) for wandb
        self._metrics["task_type"] = [0.0 if current_task == "writing" else 1.0]

        # =========== SUMMARY_NUM / SUMMARY_INTERVAL_FRAME_NUM based on task ===========
        if current_task == "writing":
            # WRITING: summary_num = random {1, 2, 3}, broadcast from rank 0
            if torch.distributed.is_available() and torch.distributed.is_initialized():
                _sn_t = torch.tensor([0], device=self.accelerator.device, dtype=torch.long)
                if torch.distributed.get_rank() == 0:
                    _sn_t[0] = random.randint(1, 3)
                torch.distributed.broadcast(_sn_t, src=0)
                summary_num = int(_sn_t.item())
            else:
                summary_num = random.randint(1, 3)
            # 反推 summary_interval_frame_num
            summary_interval_frame_num = max(1, math.ceil(global_max_video_frame_num / summary_num))
        else:
            # READING: 每个 block 42 个 frame，block 数 = ceil(self.reading_frame / 50.0)，上限 max_block
            # 直接使用 global_max_video_frame_num（已经是全局一致的）来计算，无需额外 broadcast
            _raw_block_num = math.ceil(global_max_video_frame_num / self.reading_frame )
            summary_num = max(1, min(self.max_block, _raw_block_num))
            summary_interval_frame_num = max(1, math.ceil(global_max_video_frame_num / summary_num))


        # =========== PRE-COMPUTE GLOBAL-ALIGNED grad_stage_set / summary_grad_stage_set ===========
        # Task-based gradient strategy:
        #   - writing: grad_stage_set = all stages (vision + summary grad for all)
        #   - reading: grad_stage_set = empty (only summary grad)
        # Both tasks: summary_grad_stage_set = all stages
        # ============================================================================

        if current_task == "writing":
            # WRITING: 保留所有 vision token 和 summary token 的梯度
            grad_stage_set = set(range(summary_num))
            summary_grad_stage_set = set(range(summary_num))
        else:
            # READING: 仅保留 summary token 的梯度，无 vision grad
            grad_stage_set = set()
            summary_grad_stage_set = set(range(summary_num))
        # =========== END PRE-COMPUTE ===========



        # 从 sample 中获取 time_offset（由 _apply_window_curriculum_to_sample 设置）
        # 仅在 use_origin_time=True 且启用 window curriculum 时传递 time_offset
        if self.use_origin_time and self.enable_window_curriculum:
            time_offset = inputs[0].get("time_offset", 0.0)
        else:
            time_offset = 0.0

        prompt_inputs = self.processing_class(
            text=[prompts_text[0]], 
            images=image_inputs, 
            videos=[video_inputs[0]], 
            fps=[fps_inputs[0]], 
            padding=True, 
            return_tensors="pt", 
            padding_side="left", 
            add_special_tokens=False,
            summary_text=summary_text,
            summary_num=summary_num,
            prefix_text=prefix_text,
            time_offset=time_offset,
            summary_suffix_text=self.stage_yesno_suffix_text,
            enable_stage_yesno_debug=self.enable_stage_yesno_debug,
        )


        # no longer needed after processor builds prompt_inputs
        for ex in inputs:
            ex["video_inputs"] = None
            ex["video_kwargs"] = None


        # get the summary text token ids
        if summary_text is not None and summary_text != 'timestamp':
            summary_token_ids = self.processing_class.tokenizer.encode(summary_text, add_special_tokens=False)
            suffix_token_ids = self.stage_suffix_token_ids
        else:
            summary_token_ids = None
            suffix_token_ids = None
        prompt_inputs = super()._prepare_inputs(prompt_inputs)
        prompt_ids, prompt_mask = prompt_inputs["input_ids"], prompt_inputs["attention_mask"]
        pixel_values_videos = prompt_inputs["pixel_values_videos"]
        video_grid_thw = prompt_inputs["video_grid_thw"]
        second_per_grid_ts = prompt_inputs.get("second_per_grid_ts")
        stage_gt_labels = None
        if self.enable_stage_yesno_gate and summary_token_ids is not None:
            stage_gt_labels = _build_stage_gt_labels(
                video_grid_thw=video_grid_thw,
                second_per_grid_ts=second_per_grid_ts,
                summary_num=summary_num,
                solution=inputs[0]["solution"],
                time_offset=float(time_offset),
            )

        if timing_enabled:
            self._timing_decode_preprocess += self._timing_now() - t_decode_preprocess_start

        _dbg_yesno_diag(
            self.enable_stage_yesno_debug,
            f"step={int(step)} task={current_task} local_video_frames={video_frame_num} global_max_video_frames={global_max_video_frame_num} global_max_gt_moment_sec={global_max_gt_moment_sec:.2f} force_skip={force_skip} summary_num={summary_num} summary_interval_frame_num={summary_interval_frame_num} skip_supervision={bool(inputs[0].get('skip_supervision', False))} stage_gt_labels={stage_gt_labels} gate_sampling={self.enable_stage_gate_sampling} gate_temp={self.stage_gate_sample_temperature}",
        )

        if self.print_debug:
            print(f'prompt_ids: {prompt_ids[0][-150:]}')
            print(f'prompt_text: {self.processing_class.batch_decode(prompt_ids, skip_special_tokens=False)[0].replace("<|video_pad|>", "")}')
            print(f'summary_token_ids: {summary_token_ids}')
            print(f'summary_text: {summary_text}')
            print(f'suffix_token_ids: {suffix_token_ids}')
            print(f'stage_gt_labels: {stage_gt_labels}')


        # # oom debug
        # print(f'[rank{torch.distributed.get_rank()}] OOM debug: summary with grad: {summary_grad_stage_set}; summary_token_ids len : {len(summary_token_ids)}')
        # print(f'[rank{torch.distributed.get_rank()}] OOM debug: vision with grad: {grad_stage_set}, video frame num = {video_frame_num}')
        # print(f'[rank{torch.distributed.get_rank()}] OOM debug: summary_text = {summary_text}')
    



        # Generate completions
        # GenerationConfig {
        # "do_sample": true,
        # "max_new_tokens": 512,
        # "num_return_sequences": 8,
        # "pad_token_id": 151643


        if timing_enabled:
            t_generate_rollout_start = self._timing_now()

        prompt_second_per_grid_ts = prompt_inputs['second_per_grid_ts']
        rollout_gate_traces = None
        with unwrap_model_for_generation(model, self.accelerator) as unwrapped_model:
            prompt_inputs['second_per_grid_ts'] = list(prompt_second_per_grid_ts)
            #get video token id
            video_token_id = self.processing_class.tokenizer.encode(self.processing_class.video_token)[0]


            # print(f"second_per_grid_ts: {prompt_inputs['second_per_grid_ts']}")
            # Map anchor_selection_strategy → min/max_candidate_stage for rollout.
            # - "centered" (legacy): fixed-size window == max_candidate_stage, argmax-centered.
            # - "hybrid_yesno_topk": min=anchor_min_window; NO upper cap (pass a large
            #   dummy so the inner clamp doesn't override min_window). max_candidate_stage
            #   is ignored by the hybrid branch.
            if self.anchor_selection_strategy == "hybrid_yesno_topk":
                _rollout_min_cand = self.anchor_min_window
                _rollout_max_cand = 10000
            else:
                _rollout_min_cand = self.min_candidate_stage
                _rollout_max_cand = self.max_candidate_stage
            prompt_completion_ids = unwrapped_model.generate(
                **prompt_inputs,
                generation_config=self.generation_config,
                summary_token_ids=summary_token_ids,
                suffix_token_ids=suffix_token_ids,
                enable_stage_yesno_gate=self.enable_stage_yesno_gate,
                yes_token_id=self.stage_yes_token_id,
                no_token_id=self.stage_no_token_id,
                stage_gt_labels=stage_gt_labels,
                min_candidate_stage=_rollout_min_cand,
                max_candidate_stage=_rollout_max_cand,
                enable_stage_gate_sampling=self.enable_stage_gate_sampling,
                stage_gate_sample_temperature=self.stage_gate_sample_temperature,
                enable_stage_yesno_debug=self.enable_stage_yesno_debug,
                video_token_id=video_token_id,
                drop_the_summary_token=self.drop_the_summary_token,
                keep_anchor_vision_tokens=self.keep_anchor_vision_tokens,
                short_moment_only=self.short_moment_only,
                vision_end_id=151653,  # AddedToken("<|vision_end|>")
                anchor_selection_strategy=self.anchor_selection_strategy,
            )
            rollout_gate_traces = _normalize_rollout_gate_traces(
                getattr(unwrapped_model, "_last_rollout_gate_traces", None),
                int(prompt_completion_ids.shape[0]),
            )
            actual_prefill_prompt_length = getattr(unwrapped_model, "_last_prefill_prompt_length", None)
            if self.visual_compression and actual_prefill_prompt_length is None:
                raise ValueError("Missing actual prefill prompt length after generate(); cannot slice completion_ids safely.")
            if self.enable_stage_yesno_gate and summary_token_ids is not None and rollout_gate_traces is None:
                raise ValueError("Missing rollout gate trace after generate(); cannot reuse rollout gating for scoring.")
            _dbg_yesno_diag(
                self.enable_stage_yesno_debug,
                f"step={int(step)} rollout-gate-traces count={0 if rollout_gate_traces is None else len(rollout_gate_traces)} traces={rollout_gate_traces}",
            )
            try:
                setattr(unwrapped_model, "_last_rollout_gate_traces", None)
            except Exception:
                pass

            # prompt_completion_text = self.processing_class.decode(prompt_completion_ids, skip_special_tokens=True)
            # print(f"prompt_completion_text: {prompt_completion_text}")
            
            if self.visual_compression:
                video_start_token_id = 151652 # AddedToken("<|vision_start|>"
                video_end_token_id = 151653 # AddedToken("<|vision_end|>"
                # video_token_mask = create_video_token_mask_by_range(prompt_ids, video_start_token_id, video_end_token_id)
                if summary_token_ids is None:
                    video_token_mask = create_keep_mask_drop_between_visionstart_and_visionend_for_timestamp(
                        input_ids=prompt_ids,
                        attention_mask=prompt_mask,
                        vision_start_id=video_start_token_id,
                    )
                else:
                    video_token_mask = create_keep_mask_drop_between_visionstart_and_visionend(
                        input_ids=prompt_ids,
                        attention_mask=prompt_mask,
                        vision_start_id=video_start_token_id,
                        summary_token_ids=summary_token_ids,
                        drop_the_summary_token=self.drop_the_summary_token,
                    )
                # Legacy compressed prompt length after dropping vision tokens.
                # With keep_anchor_vision_tokens enabled, generate() may use a longer
                # actual prefill prompt length, so completion slicing must use the
                # runtime value returned by _sample instead of this derived value.
                no_video_prompt_length = int(video_token_mask.sum().item())
                prompt_length = prompt_ids.size(1)
            else:
                prompt_length = prompt_ids.size(1)
                prompt_ids = prompt_completion_ids[:, :prompt_length]

        
        if self.visual_compression:
            completion_ids = prompt_completion_ids[:, int(actual_prefill_prompt_length):].clone()
        else:
            completion_ids = prompt_completion_ids[:, prompt_length:].clone()

        empty_completion_fallback = False
        if completion_ids.size(1) == 0:
            # Some degenerate generations may produce zero new tokens.
            # Keep this step numerically safe and skip supervision via zero mask.
            _guard_log("completion_ids has zero length; injecting EOS placeholder and masking it out")
            completion_ids = torch.full(
                (completion_ids.size(0), 1),
                int(self.processing_class.eos_token_id),
                dtype=torch.long,
                device=completion_ids.device,
            )
            empty_completion_fallback = True

        if timing_enabled:
            self._timing_generate_rollout += self._timing_now() - t_generate_rollout_start
            t_get_logs_prob_start = self._timing_now()

        if self.print_debug:
            if self.visual_compression:
                print(f'no_video_prompt_length: {no_video_prompt_length}')
                print(f'actual_prefill_prompt_length: {int(actual_prefill_prompt_length)}')
            print(f'completion_ids: {self.processing_class.batch_decode(completion_ids, skip_special_tokens=True)}')
            print(f'prompt_completion_ids: {self.processing_class.batch_decode(prompt_completion_ids, skip_special_tokens=True)[0]}')

            # 打印出各个rank的 completion_ids 的shape 和 video_grid_thw/pixel_values_shape，一行打印
            rank = torch.distributed.get_rank() if torch.distributed.is_initialized() else 0
            print(
                f"[diag][rank {rank}][step {getattr(self.state, 'global_step', '?')}] "
                f"completion_ids.shape: {completion_ids.shape}; "
                f"video_grid_thw={prompt_inputs['video_grid_thw'].tolist()}, "
                f"pixel_values_shape={prompt_inputs['pixel_values_videos'].shape}"
            )
        
        # Mask everything after the first EOS token
        is_eos = completion_ids == self.processing_class.eos_token_id
        device = self.accelerator.device
        eos_idx = torch.full((is_eos.size(0),), is_eos.size(1), dtype=torch.long, device=device)
        eos_idx[is_eos.any(dim=1)] = is_eos.int().argmax(dim=1)[is_eos.any(dim=1)]
        sequence_indices = torch.arange(is_eos.size(1), device=device).expand(is_eos.size(0), -1)
        completion_mask = (sequence_indices <= eos_idx.unsqueeze(1)).float() #  eos 后的所有token 都等于 0 ，其他等于 1
        if empty_completion_fallback:
            completion_mask.zero_()


        # For visual_compression path, we do staged prefill + decode and do NOT need the full attention_mask/video_grid_thw
        # expanded to (B*G). Avoiding these large copies reduces allocator pressure and OOM risk.
        if not self.visual_compression:
            prompt_mask = prompt_mask.repeat_interleave(self.num_generations, dim=0)
            # Concatenate prompt_mask with completion_mask for logit computation
            attention_mask = torch.cat([prompt_mask, completion_mask], dim=1)  # (B*G, prompt + answer)
            pixel_values_videos = prompt_inputs["pixel_values_videos"]
            video_grid_thw = prompt_inputs["video_grid_thw"].repeat_interleave(self.num_generations, dim=0)
        else:
            pixel_values_videos = prompt_inputs["pixel_values_videos"]
            video_grid_thw = prompt_inputs["video_grid_thw"]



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

        def get_the_loc_of_sub_tensors(tensor, sub_tensors_start, sub_tensors_end):
            start_loc = None
            end_loc = None
            for i in range(len(tensor)):
                if tensor[i] == sub_tensors_start[0]:
                    if torch.equal(tensor[i:i+len(sub_tensors_start)], sub_tensors_start):
                        start_loc = i
                if tensor[i] == sub_tensors_end[0]:
                    if torch.equal(tensor[i:i+len(sub_tensors_end)], sub_tensors_end):
                        end_loc = i
                if start_loc is not None and end_loc is not None:
                    return start_loc, end_loc
            else:
                return None, None



        #### modify the attention mask, no video ---> answer information flow
        if self.visual_compression:
            pad_token_id = self.processing_class.pad_token_id
            spatial_merge_size = 2
            second_per_grid_ts = prompt_second_per_grid_ts
            per_token_logps = self.logps_align_with_drop_video_staged(
                model,
                prompt_ids,
                prompt_mask,
                completion_ids,
                video_token_id,
                pad_token_id,
                video_start_token_id,
                video_end_token_id,
                summary_token_ids,
                spatial_merge_size,
                pixel_values_videos,
                video_grid_thw,
                second_per_grid_ts,
                summary_interval_frame_num=summary_interval_frame_num,
                grad_stage_set=grad_stage_set,
                summary_grad_stage_set=summary_grad_stage_set,
                suffix_token_ids=suffix_token_ids,
                stage_gt_labels=stage_gt_labels,
                collect_stage_yesno_for_loss=True,
                rollout_gate_traces=rollout_gate_traces,
            )
            # per_token_logps_ref = self.logps_align_with_drop_video(model, prompt_ids, prompt_mask, video_token_mask, completion_ids, video_token_id, pixel_values_videos, video_grid_thw)
            # print(f'per_token_logps: {per_token_logps[0][-100:]}')
            # print(f'per_token_logps_ref: {per_token_logps_ref[0][-100:]}')
            # import pdb; pdb.set_trace()
        else:
            per_token_logps = self._get_per_token_logps(model, prompt_completion_ids, attention_mask, pixel_values_videos, video_grid_thw)
            # Get rid of the prompt (-1 because of the shift done in get_per_token_logps)
            if self.print_debug:
                print(f'per_token_logps.shape: {per_token_logps.shape}')
                print(f'prompt_length: {prompt_length}')
            per_token_logps = per_token_logps[:, prompt_length - 1 :]

 
            
        if self.use_kl:
            # Save stage_yesno state from the train forward pass (has grad).
            # The ref-model call below will overwrite self._latest_stage_yesno_*
            # under inference_mode, destroying the grad graph.
            _saved_stage_yesno_logits = self._latest_stage_yesno_logits
            _saved_stage_yesno_labels = self._latest_stage_yesno_labels
            _saved_stage_yesno_stage_indices = self._latest_stage_yesno_stage_indices
            _saved_stage_yesno_keep_mask = self._latest_stage_yesno_keep_mask
            _saved_stage_yesno_actions = self._latest_stage_yesno_actions
            _saved_stage_yesno_action_valid_mask = self._latest_stage_yesno_action_valid_mask
            _saved_stage_yesno_entropy = self._latest_stage_yesno_entropy
            _saved_stage_suffix_full_logits = self._latest_stage_suffix_full_logits

            if self.visual_compression:
                with torch.inference_mode():
                    if self.ref_model is not None:
                        ref_per_token_logps = self.logps_align_with_drop_video_staged(
                            self.ref_model,
                            prompt_ids,
                            prompt_mask,
                            completion_ids,
                            video_token_id,
                            pad_token_id,
                            video_start_token_id,
                            video_end_token_id,
                            summary_token_ids,
                            spatial_merge_size,
                            pixel_values_videos,
                            video_grid_thw,
                            second_per_grid_ts,
                            summary_interval_frame_num=summary_interval_frame_num,
                            grad_stage_set=grad_stage_set,
                            summary_grad_stage_set=summary_grad_stage_set,
                            suffix_token_ids=suffix_token_ids,
                            stage_gt_labels=stage_gt_labels,
                            collect_stage_yesno_for_loss=False,
                            rollout_gate_traces=rollout_gate_traces,
                        )
                    else:
                        # PEFT path: reuse the same model weights and compute reference logps with adapters disabled.
                        # Be robust to DeepSpeedEngine wrapping (`model.module`) and to non-PEFT models.
                        ctx = (
                            model.module.disable_adapter()
                            if hasattr(model, "module") and hasattr(model.module, "disable_adapter")
                            else (model.disable_adapter() if hasattr(model, "disable_adapter") else nullcontext())
                        )
                        with ctx:
                            ref_per_token_logps = self.logps_align_with_drop_video_staged(
                                model,
                                prompt_ids,
                                prompt_mask,
                                completion_ids,
                                video_token_id,
                                pad_token_id,
                                video_start_token_id,
                                video_end_token_id,
                                summary_token_ids,
                                spatial_merge_size,
                                pixel_values_videos,
                                video_grid_thw,
                                second_per_grid_ts,
                                summary_interval_frame_num=summary_interval_frame_num,
                                grad_stage_set=grad_stage_set,
                                summary_grad_stage_set=summary_grad_stage_set,
                                suffix_token_ids=suffix_token_ids,
                                stage_gt_labels=stage_gt_labels,
                                collect_stage_yesno_for_loss=False,
                                rollout_gate_traces=rollout_gate_traces,
                            )
                    # ref_per_token_logps_old = self.logps_align_with_drop_video(self.ref_model, prompt_ids, prompt_mask, video_token_mask, completion_ids, video_token_id, pixel_values_videos, video_grid_thw)

            else:
                with torch.inference_mode():
                    if self.ref_model is not None:
                        ref_per_token_logps  = self._get_per_token_logps(self.ref_model, prompt_completion_ids, attention_mask, pixel_values_videos, video_grid_thw)
                    else:
                        # PEFT path: reuse same model with adapters disabled (robust to DeepSpeed wrapping).
                        ctx = (
                            model.module.disable_adapter()
                            if hasattr(model, "module") and hasattr(model.module, "disable_adapter")
                            else (model.disable_adapter() if hasattr(model, "disable_adapter") else nullcontext())
                        )
                        with ctx:
                            ref_per_token_logps = self._get_per_token_logps(
                                model, prompt_completion_ids, attention_mask, pixel_values_videos, video_grid_thw
                            )
                ref_per_token_logps = ref_per_token_logps[:, prompt_length - 1 :]

            # Keep tensors aligned in case a corner case truncates one path.
            common_b = min(per_token_logps.size(0), ref_per_token_logps.size(0), completion_mask.size(0))
            common_t = min(per_token_logps.size(1), ref_per_token_logps.size(1), completion_mask.size(1))
            if common_b == 0 or common_t == 0:
                _guard_log(
                    f"empty tensor before KL: per_token_logps={tuple(per_token_logps.shape)}, "
                    f"ref={tuple(ref_per_token_logps.shape)}, completion_mask={tuple(completion_mask.shape)}"
                )
                return _zero_like_train_loss()

            if (
                per_token_logps.size(0) != common_b
                or ref_per_token_logps.size(0) != common_b
                or completion_mask.size(0) != common_b
                or per_token_logps.size(1) != common_t
                or ref_per_token_logps.size(1) != common_t
                or completion_mask.size(1) != common_t
            ):
                _guard_log(
                    f"aligning tensor shapes: per_token_logps={tuple(per_token_logps.shape)}, "
                    f"ref={tuple(ref_per_token_logps.shape)}, completion_mask={tuple(completion_mask.shape)} -> "
                    f"({common_b}, {common_t})"
                )
                per_token_logps = per_token_logps[:common_b, :common_t]
                ref_per_token_logps = ref_per_token_logps[:common_b, :common_t]
                completion_mask = completion_mask[:common_b, :common_t]

            # Compute the KL divergence between the model and the reference model
            per_token_kl = torch.exp(ref_per_token_logps - per_token_logps) - (ref_per_token_logps - per_token_logps) - 1
        else:
            common_b = min(per_token_logps.size(0), completion_mask.size(0))
            common_t = min(per_token_logps.size(1), completion_mask.size(1))
            if common_b == 0 or common_t == 0:
                _guard_log(
                    f"empty tensor before zero-KL path: per_token_logps={tuple(per_token_logps.shape)}, "
                    f"completion_mask={tuple(completion_mask.shape)}"
                )
                return _zero_like_train_loss()

            if (
                per_token_logps.size(0) != common_b
                or completion_mask.size(0) != common_b
                or per_token_logps.size(1) != common_t
                or completion_mask.size(1) != common_t
            ):
                _guard_log(
                    f"aligning tensor shapes in zero-KL path: per_token_logps={tuple(per_token_logps.shape)}, "
                    f"completion_mask={tuple(completion_mask.shape)} -> ({common_b}, {common_t})"
                )
                per_token_logps = per_token_logps[:common_b, :common_t]
                completion_mask = completion_mask[:common_b, :common_t]

            per_token_kl = torch.zeros_like(per_token_logps)

        # Restore stage_yesno state saved before the ref-model call.
        # The ref-model path (under inference_mode) overwrites self._latest_stage_yesno_*
        # with no-grad tensors, destroying the computation graph from the train forward.
        if self.use_kl:
            self._latest_stage_yesno_logits = _saved_stage_yesno_logits
            self._latest_stage_yesno_labels = _saved_stage_yesno_labels
            self._latest_stage_yesno_stage_indices = _saved_stage_yesno_stage_indices
            self._latest_stage_yesno_keep_mask = _saved_stage_yesno_keep_mask
            self._latest_stage_yesno_actions = _saved_stage_yesno_actions
            self._latest_stage_yesno_action_valid_mask = _saved_stage_yesno_action_valid_mask
            self._latest_stage_yesno_entropy = _saved_stage_yesno_entropy
            self._latest_stage_suffix_full_logits = _saved_stage_suffix_full_logits

        bad_logps = (~torch.isfinite(per_token_logps)).sum().item()
        bad_kl = (~torch.isfinite(per_token_kl)).sum().item()
        if bad_logps > 0 or bad_kl > 0:
            _guard_log(
                f"non-finite detected before loss: bad_logps={int(bad_logps)}, bad_kl={int(bad_kl)}, "
                f"completion_shape={tuple(completion_ids.shape)}"
            )
            per_token_logps = torch.nan_to_num(per_token_logps, nan=0.0, posinf=0.0, neginf=0.0)
            per_token_kl = torch.nan_to_num(per_token_kl, nan=0.0, posinf=0.0, neginf=0.0)


        stage_logits = torch.empty((0, 2), dtype=torch.float32, device=device)
        stage_labels = torch.empty((0,), dtype=torch.float32, device=device)
        stage_yesno_actions = torch.empty((0, 0), dtype=torch.long, device=device)
        stage_action_valid_mask = torch.zeros((0, 0), dtype=torch.bool, device=device)
        stage_yesno_entropy = torch.empty((0,), dtype=torch.float32, device=device)
        if self.visual_compression and self.enable_stage_yesno_gate:
            raw_stage_logits = self._latest_stage_yesno_logits
            if step <= 3 and rank == 0:
                _guard_log(
                    f"[READ-SELF] raw_stage_logits type={type(raw_stage_logits)} "
                    f"requires_grad={raw_stage_logits.requires_grad if isinstance(raw_stage_logits, torch.Tensor) else 'N/A'} "
                    f"grad_fn={raw_stage_logits.grad_fn if isinstance(raw_stage_logits, torch.Tensor) else 'N/A'} "
                    f"id={id(raw_stage_logits)}"
                )
            raw_stage_labels = self._latest_stage_yesno_labels
            raw_stage_actions = self._latest_stage_yesno_actions
            raw_stage_action_valid_mask = self._latest_stage_yesno_action_valid_mask
            raw_stage_entropy = self._latest_stage_yesno_entropy
            # NOTE: use .float() to preserve grad_fn from checkpoint; .to(dtype=) can detach.
            stage_logits = (
                raw_stage_logits.to(device=device).float()
                if isinstance(raw_stage_logits, torch.Tensor)
                else torch.empty((0, 2), dtype=torch.float32, device=device)
            )
            stage_labels = (
                raw_stage_labels.to(device=device, dtype=torch.float32)
                if isinstance(raw_stage_labels, torch.Tensor)
                else torch.empty((0,), dtype=torch.float32, device=device)
            )
            stage_yesno_actions = (
                raw_stage_actions.to(device=device, dtype=torch.long)
                if isinstance(raw_stage_actions, torch.Tensor)
                else torch.empty((0, 0), dtype=torch.long, device=device)
            )
            stage_action_valid_mask = (
                raw_stage_action_valid_mask.to(device=device, dtype=torch.bool)
                if isinstance(raw_stage_action_valid_mask, torch.Tensor)
                else torch.zeros((stage_yesno_actions.shape[0], stage_yesno_actions.shape[1]), dtype=torch.bool, device=device)
            )
            stage_yesno_entropy = (
                raw_stage_entropy.to(device=device, dtype=torch.float32)
                if isinstance(raw_stage_entropy, torch.Tensor)
                else torch.empty((0,), dtype=torch.float32, device=device)
            )
            if self.enable_stage_yesno_debug:
                yes_logits_for_debug = stage_logits[:, 0] if stage_logits.numel() > 0 else torch.empty((0,), dtype=torch.float32, device=device)
                valid_yes_probs_for_debug = torch.softmax(yes_logits_for_debug, dim=0) if yes_logits_for_debug.numel() > 0 else torch.empty((0,), dtype=torch.float32, device=device)
                print(
                    f"[ANCHOR-RL] stage_logits_shape={tuple(stage_logits.shape)} "
                    f"stage_labels={stage_labels.tolist()} yes_logits={yes_logits_for_debug.tolist()} yes_probs={valid_yes_probs_for_debug.tolist()} "
                    f"gate_action_valid_count={int(stage_action_valid_mask.sum().item())} "
                    f"current_task={current_task} stage_entropy={float(stage_yesno_entropy.mean().item()) if stage_yesno_entropy.numel() > 0 else 0.0:.6f}"
                )

            # --- Suffix logit diagnostics (first 5 steps, rank 0 only) ---
            _diag_step = int(getattr(self.state, "global_step", 0))
            _diag_rank = torch.distributed.get_rank() if torch.distributed.is_initialized() else 0
            if _diag_step < 5 and _diag_rank == 0:
                _diag_tokenizer = self.processing_class.tokenizer if hasattr(self.processing_class, "tokenizer") else self.processing_class
                _diag_output_path = os.path.join(self.args.output_dir, "suffix_logit_diagnostic.txt")
                _diagnose_suffix_logits(
                    stage_suffix_full_logits=getattr(self, "_latest_stage_suffix_full_logits", None),
                    stage_logits=stage_logits,
                    yes_token_id=self.stage_yes_token_id,
                    no_token_id=self.stage_no_token_id,
                    tokenizer=_diag_tokenizer,
                    output_path=_diag_output_path,
                    step=_diag_step,
                    stage_gt_labels=stage_gt_labels,
                )

        if timing_enabled:
            self._timing_get_logps += self._timing_now() - t_get_logs_prob_start
            t_reward_advantage_start = self._timing_now()

        # Decode the generated completions
        completions = self.processing_class.batch_decode(completion_ids, skip_special_tokens=True)
        # print('completions', completions)
        if is_conversational(inputs[0]):
            completions = [[{"role": "assistant", "content": completion}] for completion in completions]



        # print(f'gt timestamp = {inputs[0]["solution"]}')
        # print(f'--------------------------------')
        completion_text = [self.processing_class.decode(completion_ids[i], skip_special_tokens=True) for i in range(len(completion_ids))]
        # for i in range(len(completion_text)):
        #     if self.stage == 2 and self.apply_off_policy_rollout and i == off_policy_rollout_idx:
        #         print('off_policy:')
        #     print(f'completion_text[{i}] = {completion_text[i]}')
        #     print(f'--------------------------------')


        anchor_rewards = torch.zeros((completion_ids.size(0),), dtype=torch.float32, device=device)
        visible_has_gt_mask = torch.zeros((completion_ids.size(0),), dtype=torch.bool, device=device)
        sampled_anchor_indices = torch.full((completion_ids.size(0),), -1, dtype=torch.long, device=device)
        if self.visual_compression and self.enable_stage_yesno_gate:
            anchor_rewards, visible_has_gt_mask, sampled_anchor_indices = _build_anchor_rewards_and_visibility(
                rollout_gate_traces=rollout_gate_traces,
                stage_gt_labels=stage_gt_labels,
                expected_rollout_count=int(completion_ids.size(0)),
                anchor_visible_stage_num=self.anchor_visible_stage_num,
                device=device,
            )

        # Compute the rewards
        prompts = [prompt for prompt in prompts for _ in range(self.num_generations)]
        rewards_per_func = torch.zeros(len(prompts), len(self.reward_funcs), device=device)
        skip_supervision_mask = []
        for example in inputs:
            flag = bool(example.get("skip_supervision", False))
            skip_supervision_mask.extend([flag] * self.num_generations)
        skip_supervision_mask = torch.tensor(skip_supervision_mask, dtype=torch.bool, device=device)

        # 
        for i, (reward_func, reward_processing_class) in enumerate(zip(self.reward_funcs, self.reward_processing_classes)):
            if isinstance(reward_func, PreTrainedModel):
                if is_conversational(inputs[0]):
                    messages = [{"messages": p + c} for p, c in zip(prompts, completions)]
                    texts = [apply_chat_template(x, reward_processing_class)["text"] for x in messages]
                else:
                    texts = [p + c for p, c in zip(prompts, completions)]
                reward_inputs = reward_processing_class(
                    texts, return_tensors="pt", padding=True, padding_side="right", add_special_tokens=False
                )
                reward_inputs = super()._prepare_inputs(reward_inputs)
                with torch.inference_mode():
                    rewards_per_func[:, i] = reward_func(**reward_inputs).logits[:, 0]  # Shape (B*G,)
            else:
                # Repeat all input columns (but "prompt" and "completion") to match the number of generations
                reward_kwargs = {key: [] for key in inputs[0].keys() if key not in ["prompt", "completion"]}
                for key in reward_kwargs:
                    for example in inputs:
                        # Repeat each value in the column for `num_generations` times
                        reward_kwargs[key].extend([example[key]] * self.num_generations)
                output_reward_func = reward_func(prompts=prompts, completions=completions, **reward_kwargs)
                rewards_per_func[:, i] = torch.tensor(output_reward_func, dtype=torch.float32, device=device)

        if skip_supervision_mask.any():
            rewards_per_func[skip_supervision_mask, :] = 0.0
            anchor_rewards[skip_supervision_mask] = 0.0

        if self.visual_compression and self.enable_stage_yesno_gate:
            rewards_per_func[~visible_has_gt_mask, :] = 0.0

          
        # Sum the rewards from all reward functions : IoU + format, and given that format == 0 
        grounding_rewards = rewards_per_func.sum(dim=1)

        # --- Out-of-window penalty: penalize predictions extending beyond visible window ---
        if self.visual_compression and self.enable_stage_yesno_gate and self.out_of_window_penalty_lambda > 0.0:
            stage_time_infos = _build_stage_time_infos(
                num_segments=int(video_grid_thw[0, 0].item()) if isinstance(video_grid_thw, torch.Tensor) and video_grid_thw.numel() > 0 else 0,
                summary_num=summary_num,
                second_per_grid_t=float(second_per_grid_ts.view(-1)[0].item()) if isinstance(second_per_grid_ts, torch.Tensor) and second_per_grid_ts.numel() > 0 else 1.0,
                time_offset=float(time_offset),
            )
            visible_windows = _compute_visible_window_time_range(
                rollout_gate_traces=rollout_gate_traces,
                stage_time_infos=stage_time_infos,
                expected_rollout_count=int(grounding_rewards.numel()),
            )
            oow_penalty_factors = _compute_out_of_window_penalty(
                completion_texts=completion_text,
                visible_windows=visible_windows,
                lambda_out=self.out_of_window_penalty_lambda,
                device=device,
            )
            grounding_rewards = grounding_rewards * oow_penalty_factors
            if self.print_debug:
                print(f'out_of_window_penalty_factors: {oow_penalty_factors.tolist()}')
                print(f'visible_windows: {visible_windows}')
        weighted_anchor_rewards = float(self.anchor_reward_weight) * anchor_rewards
        total_rewards = grounding_rewards + weighted_anchor_rewards
        no_off_policy_flag = False
        if self.stage == 1 and self.apply_off_policy_rollout and self.hard_case_no_off_policy:
            max_on_policy_reward = total_rewards[1:].max()
            try:
                if max_on_policy_reward < 0.3:
                    no_off_policy_flag = True
                    droped_total_rewards, total_rewards = total_rewards[0:1], total_rewards[1:]
                    droped_grounding_rewards, grounding_rewards = grounding_rewards[0:1], grounding_rewards[1:]
                    droped_anchor_rewards, anchor_rewards = anchor_rewards[0:1], anchor_rewards[1:]
                    droped_weighted_anchor_rewards, weighted_anchor_rewards = weighted_anchor_rewards[0:1], weighted_anchor_rewards[1:]
            except:
                no_off_policy_flag = False
        

        if self.print_debug:
            print('total_rewards before transform', total_rewards)
            print('grounding_rewards before transform', grounding_rewards)
            print('weighted_anchor_rewards', weighted_anchor_rewards)
    
        if self.do_reward_transform:
            grounding_rewards = transform_rewards(grounding_rewards)
            total_rewards = grounding_rewards + weighted_anchor_rewards

        if self.print_debug:
            print('total_rewards after transform', total_rewards)
        if no_off_policy_flag:
            num_generations = self.num_generations - 1
        else:
            num_generations = self.num_generations

        # Compute grouped-wise rewards
        remainder = total_rewards.numel() % num_generations
        if remainder != 0:
            valid = total_rewards.numel() - remainder
            _guard_log(
                f"rewards size {int(total_rewards.numel())} is not divisible by num_generations={int(num_generations)}; "
                f"truncating tail {int(remainder)}"
            )
            total_rewards = total_rewards[:valid]
            grounding_rewards = grounding_rewards[:valid]
            anchor_rewards = anchor_rewards[:valid]
            weighted_anchor_rewards = weighted_anchor_rewards[:valid]
            rewards_per_func = rewards_per_func[:valid]
            per_token_logps = per_token_logps[:valid]
            per_token_kl = per_token_kl[:valid]
            completion_mask = completion_mask[:valid]
            stage_action_valid_mask = stage_action_valid_mask[:valid]
            stage_yesno_actions = stage_yesno_actions[:valid]
            visible_has_gt_mask = visible_has_gt_mask[:valid]
            sampled_anchor_indices = sampled_anchor_indices[:valid]

        if self.visual_compression and self.enable_stage_yesno_gate:
            grounding_advantages, mean_grouped_rewards, std_grouped_rewards = compute_group_advantages(
                grounding_rewards,
                num_generations,
                valid_mask=visible_has_gt_mask,
            )
            anchor_advantages, _, _ = compute_group_advantages(
                anchor_rewards,
                num_generations,
                valid_mask=None,
            )
        else:
            grounding_advantages, mean_grouped_rewards, std_grouped_rewards = compute_group_advantages(
                grounding_rewards,
                num_generations,
                valid_mask=None,
            )
            anchor_advantages, _, _ = compute_group_advantages(
                anchor_rewards,
                num_generations,
                valid_mask=None,
            )

    

        if self.stage == 1 and self.apply_off_policy_rollout and self.enhance_off_policy:
            # enhance the advantages of the off policy rollout
            assert not self.hard_case_no_off_policy, "hard_case_no_off_policy and enhance_off_policy cannot be True at the same time"

            grounding_advantages = torch.cat([grounding_advantages[:1] * enhance_ratio, grounding_advantages[1:]], dim=0)
            anchor_advantages = torch.cat([anchor_advantages[:1] * enhance_ratio, anchor_advantages[1:]], dim=0)


        if no_off_policy_flag:
            droped_logs,per_token_logps = per_token_logps[0:1], per_token_logps[1:]
            droped_kl, per_token_kl = per_token_kl[0:1], per_token_kl[1:]
            droped_completion_mask, completion_mask = completion_mask[0:1], completion_mask[1:]
            stage_action_valid_mask = stage_action_valid_mask[1:]
            stage_yesno_actions = stage_yesno_actions[1:]
            visible_has_gt_mask = visible_has_gt_mask[1:]
            sampled_anchor_indices = sampled_anchor_indices[1:]
            grounding_advantages = grounding_advantages[1:]
            anchor_advantages = anchor_advantages[1:]

        if timing_enabled:
            self._timing_reward_advantage += self._timing_now() - t_reward_advantage_start
            self._timing_compute_loss_calls += 1

        if self.print_debug:
            print('grounding_advantages', grounding_advantages)
            print('anchor_advantages', anchor_advantages)
            print('beta', self.beta) # 检查一下有没有设置beta
            # import pdb; pdb.set_trace()
        
        # x - x.detach() allows for preserving gradients from x
        per_token_loss = torch.exp(per_token_logps - per_token_logps.detach()) * grounding_advantages.unsqueeze(1)
        per_token_loss = -(per_token_loss - self.beta * per_token_kl)
        per_token_loss = torch.nan_to_num(per_token_loss, nan=0.0, posinf=0.0, neginf=0.0)
        if self.visual_compression and self.enable_stage_yesno_gate:
            per_token_loss = per_token_loss * visible_has_gt_mask[: per_token_loss.size(0)].unsqueeze(1).to(per_token_loss.dtype)

        token_count = completion_mask.sum(dim=1).clamp_min(1.0)
        grounding_loss = ((per_token_loss * completion_mask).sum(dim=1) / token_count).mean()
        loss = float(self.grounding_loss_weight) * grounding_loss
        if self.visual_compression and self.enable_stage_yesno_gate and stage_logits.size(0) > 0 and anchor_advantages.numel() > 0:
            # Gradient diagnostic (first 3 steps, rank 0 only)
            if step <= 3 and rank == 0:
                _guard_log(
                    f"[ANCHOR-GRAD-CHECK] stage_logits.requires_grad={stage_logits.requires_grad} "
                    f"stage_logits.grad_fn={stage_logits.grad_fn} "
                    f"stage_logits.shape={tuple(stage_logits.shape)} "
                    f"per_token_logps.requires_grad={per_token_logps.requires_grad} "
                    f"per_token_logps.grad_fn={per_token_logps.grad_fn} "
                    f"anchor_advantages nonzero={int((anchor_advantages != 0).sum().item())}/{int(anchor_advantages.numel())} "
                    f"grounding_loss.grad_fn={grounding_loss.grad_fn} "
                    f"grounding_loss_weight={self.grounding_loss_weight}"
                )
            diff_logits = stage_logits[:, 0] - stage_logits[:, 1]
            yes_log_probs = F.log_softmax(diff_logits, dim=0)
            safe_anchor_indices = sampled_anchor_indices.clamp_min(0).clamp_max(max(0, stage_logits.size(0) - 1))
            selected_anchor_log_probs = yes_log_probs.gather(0, safe_anchor_indices)
            valid_anchor_mask = (sampled_anchor_indices >= 0).to(selected_anchor_log_probs.dtype)
            anchor_policy_loss = -(
                selected_anchor_log_probs * anchor_advantages * valid_anchor_mask
            ).sum() / valid_anchor_mask.sum().clamp_min(1.0)
            loss = loss + float(self.anchor_reward_weight) * anchor_policy_loss
        loss = torch.nan_to_num(loss, nan=0.0, posinf=0.0, neginf=0.0)
        if not torch.isfinite(loss):
            _guard_log("loss is still non-finite after sanitization, forcing zero-like train loss")
            loss = _zero_like_train_loss()

        # Log the metrics
        if no_off_policy_flag:
            completion_mask = torch.cat([droped_completion_mask, completion_mask], dim=0)
            per_token_kl = torch.cat([droped_kl, per_token_kl], dim=0)
            total_rewards = torch.cat([droped_total_rewards, total_rewards], dim=0)
            grounding_rewards = torch.cat([droped_grounding_rewards, grounding_rewards], dim=0)
            anchor_rewards = torch.cat([droped_anchor_rewards, anchor_rewards], dim=0)
            weighted_anchor_rewards = torch.cat([droped_weighted_anchor_rewards, weighted_anchor_rewards], dim=0)
            std_grouped_rewards = torch.cat([std_grouped_rewards[0:1], std_grouped_rewards], dim=0)

        metrics_exclude_off_policy = bool(self.stage == 1 and self.apply_off_policy_rollout)
        metrics_start_idx = 1 if metrics_exclude_off_policy else 0
        metrics_group_size = max(1, self.num_generations - 1) if metrics_exclude_off_policy else max(1, self.num_generations)

        completion_length = self.accelerator.gather_for_metrics(completion_mask.sum(1)).float().mean().item()
        self._metrics["completion_length"].append(completion_length)

        metric_rewards_per_func = rewards_per_func[metrics_start_idx:]
        if metric_rewards_per_func.size(0) == 0:
            metric_rewards_per_func = rewards_per_func
        reward_per_func = self.accelerator.gather_for_metrics(metric_rewards_per_func).mean(0)

        for i, reward_func in enumerate(self.reward_funcs):
            if isinstance(reward_func, PreTrainedModel):
                reward_func_name = reward_func.config._name_or_path.split("/")[-1]
            else:
                reward_func_name = reward_func.__name__
            self._metrics[f"rewards/{reward_func_name}"].append(reward_per_func[i].item())

        reward_per_func = self.accelerator.gather_for_metrics(metric_rewards_per_func).max(0)

        # for i, reward_func in enumerate(self.reward_funcs):
        #     if isinstance(reward_func, PreTrainedModel):
        #         reward_func_name = reward_func.config._name_or_path.split("/")[-1]
        #     else:
        #         reward_func_name = reward_func.__name__

        #     self._metrics[f"rewards-max/{reward_func_name}"].append(reward_per_func[i].item())

        metric_rewards = total_rewards[metrics_start_idx:]
        if metric_rewards.numel() == 0:
            metric_rewards = total_rewards
        self._metrics["reward"].append(self.accelerator.gather_for_metrics(metric_rewards).mean().item())

        metric_reward_std_all = std_grouped_rewards[metrics_start_idx:]
        if metric_reward_std_all.numel() == 0:
            metric_reward_std_all = std_grouped_rewards
        self._metrics["reward_std_all"].append(self.accelerator.gather_for_metrics(metric_reward_std_all).mean().item())

        tail_rewards = metric_rewards
        tail_remainder = tail_rewards.numel() % metrics_group_size
        if tail_remainder != 0:
            _guard_log(
                f"tail rewards size {int(tail_rewards.numel())} not divisible by {int(metrics_group_size)}; "
                f"dropping tail {int(tail_remainder)} for reward_std metric"
            )
            tail_rewards = tail_rewards[: tail_rewards.numel() - tail_remainder]

        if tail_rewards.numel() == 0:
            reward_std_metric = torch.zeros((1,), dtype=total_rewards.dtype, device=total_rewards.device)
        else:
            reward_std_metric = tail_rewards.view(-1, metrics_group_size).std(dim=1)
            reward_std_metric = reward_std_metric.repeat_interleave(metrics_group_size, dim=0)

        self._metrics["reward_std"].append(self.accelerator.gather_for_metrics(reward_std_metric).mean().item())

        mean_kl = ((per_token_kl * completion_mask).sum(dim=1) / completion_mask.sum(dim=1).clamp_min(1.0)).mean()
        mean_kl = torch.nan_to_num(mean_kl, nan=0.0, posinf=0.0, neginf=0.0)
        self._metrics["kl"].append(self.accelerator.gather_for_metrics(mean_kl).mean().item())
        self._metrics["anchor_reward"].append(self.accelerator.gather_for_metrics(anchor_rewards.detach()).mean().item())
        self._metrics["grounding_reward"].append(self.accelerator.gather_for_metrics(grounding_rewards.detach()).mean().item())
        if self.visual_compression and self.enable_stage_yesno_gate and self.out_of_window_penalty_lambda > 0.0:
            self._metrics["out_of_window_penalty"].append(self.accelerator.gather_for_metrics(oow_penalty_factors.detach()).mean().item())
        self._metrics["visible_has_gt_rate"].append(self.accelerator.gather_for_metrics(visible_has_gt_mask.to(torch.float32)).mean().item())
        gate_valid_count = stage_action_valid_mask.to(torch.float32).sum()
        gate_keep_rate = (((stage_yesno_actions == 0) & stage_action_valid_mask).to(torch.float32).sum() / gate_valid_count.clamp_min(1.0))
        gate_entropy_mean = (
            (stage_yesno_entropy * torch.ones_like(stage_yesno_entropy, dtype=torch.float32)).sum() /
            torch.ones_like(stage_yesno_entropy, dtype=torch.float32).sum().clamp_min(1.0)
            if stage_yesno_entropy.numel() > 0 else torch.zeros((), dtype=torch.float32, device=device)
        )
        self._metrics["anchor_gate_valid_count"].append(self.accelerator.gather_for_metrics(gate_valid_count.detach()).mean().item())
        self._metrics["anchor_gate_keep_rate"].append(self.accelerator.gather_for_metrics(gate_keep_rate.detach()).mean().item())
        self._metrics["anchor_gate_entropy"].append(self.accelerator.gather_for_metrics(gate_entropy_mean.detach()).mean().item())
        self._metrics["anchor_stage_idx_mean"].append(self.accelerator.gather_for_metrics(sampled_anchor_indices.to(torch.float32)).mean().item())

        return loss

    def log(self, logs: dict[str, float], start_time: Optional[float] = None) -> None:
        metrics = {key: sum(val) / len(val) for key, val in self._metrics.items()}  # average the metrics
        logs = {**logs, **metrics}
        if version.parse(transformers.__version__) >= version.parse("4.47.0.dev0"):
            super().log(logs, start_time)
        else:  # transformers<=4.46
            super().log(logs)
        self._metrics.clear()

    def create_model_card(
        self,
        model_name: Optional[str] = None,
        dataset_name: Optional[str] = None,
        tags: Union[str, list[str], None] = None,
    ):
        """
        Creates a draft of a model card using the information available to the `Trainer`.

        Args:
            model_name (`str` or `None`, *optional*, defaults to `None`):
                Name of the model.
            dataset_name (`str` or `None`, *optional*, defaults to `None`):
                Name of the dataset used for training.
            tags (`str`, `list[str]` or `None`, *optional*, defaults to `None`):
                Tags to be associated with the model card.
        """
        if not self.is_world_process_zero():
            return

        if hasattr(self.model.config, "_name_or_path") and not os.path.isdir(self.model.config._name_or_path):
            base_model = self.model.config._name_or_path
        else:
            base_model = None

        tags = tags or []
        if isinstance(tags, str):
            tags = [tags]

        if hasattr(self.model.config, "unsloth_version"):
            tags.append("unsloth")

        citation = textwrap.dedent(
            """\
            @article{zhihong2024deepseekmath,
                title        = {{DeepSeekMath: Pushing the Limits of Mathematical Reasoning in Open Language Models}},
                author       = {Zhihong Shao and Peiyi Wang and Qihao Zhu and Runxin Xu and Junxiao Song and Mingchuan Zhang and Y. K. Li and Y. Wu and Daya Guo},
                year         = 2024,
                eprint       = {arXiv:2402.03300},
            """
        )

        model_card = generate_model_card(
            base_model=base_model,
            model_name=model_name,
            hub_model_id=self.hub_model_id,
            dataset_name=dataset_name,
            tags=tags,
            wandb_url=None,
            comet_url=get_comet_experiment_url(),
            trainer_name="GRPO",
            trainer_citation=citation,
            paper_title="DeepSeekMath: Pushing the Limits of Mathematical Reasoning in Open Language Models",
            paper_id="2402.03300",
        )

        model_card.save(os.path.join(self.args.output_dir, "README.md"))
