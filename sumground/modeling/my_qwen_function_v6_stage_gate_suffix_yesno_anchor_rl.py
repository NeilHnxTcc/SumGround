import os
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Tuple, Union

import torch
import torch.nn as nn
import transformers
from transformers.cache_utils import Cache, DynamicCache
from transformers.generation.configuration_utils import GenerationConfig
from transformers.generation.logits_process import LogitsProcessorList
from transformers.generation.stopping_criteria import MaxLengthCriteria, StoppingCriteriaList
from transformers.generation.streamers import BaseStreamer
from transformers.generation.utils import (
    GenerateDecoderOnlyOutput,
    GenerateEncoderDecoderOutput,
    GenerateNonBeamOutput,
)
from transformers.modeling_utils import ModelOutput

from sumground.modeling.my_qwen_function_v6 import (
    _build_dummy_pv_for_zero3,
    _build_stage_ranges_by_summaries,
    _build_stage_ranges_by_summaries_for_timestamp,
    _count_video_tokens_1d,
    _drop_mm_inputs_after_prefill,
    _find_subseq_starts_1d,
    _get_image_nums_and_video_nums,
    _qwen25vl_get_rope_index_3d_chunk,
    _sample as _sample_v6_base,
    create_keep_mask_drop_between_visionstart_and_visionend,
    create_keep_mask_drop_between_visionstart_and_visionend_for_timestamp,
)


DEBUG_PREFIX = "[K-STAGE-PREFILL]"


@dataclass
class StageSegmentResult:
    stage_idx: int
    kept_ids: torch.Tensor
    kept_positions: torch.Tensor
    kept_cache: Optional[DynamicCache] = None  # DEPRECATED: 不再存储 cache 片段，设为 None
    cache_start: int = 0  # 在 accumulated_cache 中的起始位置
    cache_end: int = 0    # 在 accumulated_cache 中的结束位置
    gate_enabled: bool = False
    gate_keep_summary: Optional[bool] = None
    gate_label: Optional[float] = None
    gate_logits_yes_no: Optional[torch.Tensor] = None
    summary_token_span: Optional[Tuple[int, int]] = None
    suffix_token_span: Optional[Tuple[int, int]] = None
    stage_time_range: Optional[Tuple[float, float]] = None


@dataclass
class SingleSamplePrefillResult:
    final_cache: DynamicCache
    final_input_ids: torch.Tensor
    final_attention_mask: torch.Tensor
    next_logits: torch.Tensor
    max_pos_so_far: int
    stage_segments: List[StageSegmentResult]
    stage_yesno_logits: Optional[torch.Tensor] = None
    stage_yesno_labels: Optional[torch.Tensor] = None
    stage_yesno_stage_indices: Optional[torch.Tensor] = None
    stage_yesno_keep_mask: Optional[torch.Tensor] = None
    stage_yesno_actions: Optional[torch.Tensor] = None
    anchor_stage_idx: int = -1
    stage_yesno_fallback_used: bool = False
    stage_suffix_full_logits: Optional[List[torch.Tensor]] = None  # [num_stages] list of [vocab_size] logits at suffix last token
    pre_tail_seq_len: int = 0  # tail forward 前 accumulated_cache 的序列长度
    anchor_vision_len: int = 0  # anchor stage 保留的 vision token 数量 (keep_anchor_vision_tokens 启用时)
    cached_visual_stage_indices: Optional[List[int]] = None



def _build_rollout_gate_trace(result: SingleSamplePrefillResult) -> Dict[str, Any]:
    stage_indices = []
    if isinstance(result.stage_yesno_stage_indices, torch.Tensor):
        stage_indices = [int(x) for x in result.stage_yesno_stage_indices.view(-1).tolist()]
    stage_keep_mask = []
    if isinstance(result.stage_yesno_keep_mask, torch.Tensor):
        stage_keep_mask = [bool(x) for x in result.stage_yesno_keep_mask.view(-1).tolist()]
    stage_actions = []
    if isinstance(result.stage_yesno_actions, torch.Tensor):
        stage_actions = [int(x) for x in result.stage_yesno_actions.view(-1).tolist()]
    elif len(stage_keep_mask) > 0:
        stage_actions = [0 if keep else 1 for keep in stage_keep_mask]
    # Per-stage yes/no logits (shape [N, 2]); used downstream for diagnostics
    # (anchor confidence, margin, softmax probabilities over stages, etc.).
    yes_logits: List[float] = []
    no_logits: List[float] = []
    if isinstance(result.stage_yesno_logits, torch.Tensor) and result.stage_yesno_logits.numel() > 0:
        _logits_cpu = result.stage_yesno_logits.detach().float().cpu()
        if _logits_cpu.dim() == 2 and _logits_cpu.size(1) >= 2:
            yes_logits = [float(x) for x in _logits_cpu[:, 0].tolist()]
            no_logits = [float(x) for x in _logits_cpu[:, 1].tolist()]
    if len(stage_indices) != len(stage_keep_mask) or len(stage_indices) != len(stage_actions):
        raise ValueError(
            f"Rollout gate trace length mismatch: stage_indices={len(stage_indices)} keep_mask={len(stage_keep_mask)} actions={len(stage_actions)}"
        )
    return {
        "stage_indices": stage_indices,
        "stage_keep_mask": stage_keep_mask,
        "stage_actions": stage_actions,
        "anchor_stage_idx": int(getattr(result, "anchor_stage_idx", -1)),
        "visible_stage_indices": [
            int(stage_idx) for stage_idx, keep in zip(stage_indices, stage_keep_mask) if bool(keep)
        ],
        "cached_visual_stage_indices": [
            int(stage_idx) for stage_idx in (getattr(result, "cached_visual_stage_indices", None) or [])
        ],
        "fallback_used": bool(result.stage_yesno_fallback_used),
        "yes_logits": yes_logits,
        "no_logits": no_logits,
    }



def _rollout_gate_trace_to_keep_map(
    rollout_gate_trace: Optional[Dict[str, List[Union[int, bool]]]]
) -> Optional[Dict[int, bool]]:
    if rollout_gate_trace is None:
        return None
    stage_indices = [int(x) for x in rollout_gate_trace.get("stage_indices", [])]
    stage_keep_mask = [bool(x) for x in rollout_gate_trace.get("stage_keep_mask", [])]
    if len(stage_indices) != len(stage_keep_mask):
        raise ValueError(
            f"Invalid rollout gate trace: stage_indices={len(stage_indices)} keep_mask={len(stage_keep_mask)}"
        )
    return {int(stage_idx): bool(keep) for stage_idx, keep in zip(stage_indices, stage_keep_mask)}



def _dbg(msg: str) -> None:
    return None


def _dbg_yesno(enabled: bool, msg: str) -> None:
    if enabled:
        print(f"[YESNO-GATE] {msg}")



def _get_visual_owner(model):
    return model.module if hasattr(model, "module") else model



def _clone_dynamic_cache_keep_graph(past: Optional[DynamicCache]) -> DynamicCache:
    new = DynamicCache()
    if past is None:
        return new
    new.key_cache = [None if k is None else k.clone() for k in getattr(past, "key_cache", [])]
    new.value_cache = [None if v is None else v.clone() for v in getattr(past, "value_cache", [])]
    for attr in ["_seen_tokens"]:
        if hasattr(past, attr):
            setattr(new, attr, getattr(past, attr))
    return new



def _slice_cache_row_range(past: DynamicCache, row_idx: int, start: int, end: int) -> DynamicCache:
    out = DynamicCache()
    out.key_cache = []
    out.value_cache = []
    for k, v in zip(getattr(past, "key_cache", []), getattr(past, "value_cache", [])):
        if k is None:
            out.key_cache.append(None)
            out.value_cache.append(None)
            continue
        out.key_cache.append(k[row_idx : row_idx + 1, :, start:end, :].clone())
        out.value_cache.append(v[row_idx : row_idx + 1, :, start:end, :].clone())
    if hasattr(past, "_seen_tokens"):
        out._seen_tokens = end - start
    return out



def _append_cache_segment(total_cache: Optional[DynamicCache], seg_cache: Optional[DynamicCache]) -> DynamicCache:
    if seg_cache is None:
        return _clone_dynamic_cache_keep_graph(total_cache)
    if total_cache is None or len(getattr(total_cache, "key_cache", [])) == 0:
        return _clone_dynamic_cache_keep_graph(seg_cache)

    out = DynamicCache()
    out.key_cache = []
    out.value_cache = []
    for total_k, total_v, seg_k, seg_v in zip(total_cache.key_cache, total_cache.value_cache, seg_cache.key_cache, seg_cache.value_cache):
        if total_k is None:
            out.key_cache.append(None if seg_k is None else seg_k.clone())
            out.value_cache.append(None if seg_v is None else seg_v.clone())
            continue
        if seg_k is None or seg_k.shape[2] == 0:
            out.key_cache.append(total_k.clone())
            out.value_cache.append(total_v.clone())
            continue
        out.key_cache.append(torch.cat([total_k, seg_k], dim=2))
        out.value_cache.append(torch.cat([total_v, seg_v], dim=2))
    if hasattr(total_cache, "_seen_tokens"):
        out._seen_tokens = int(total_cache._seen_tokens) + int(getattr(seg_cache, "_seen_tokens", 0))
    return out



def _pack_caches_leftpad(sample_caches: List[DynamicCache]) -> DynamicCache:
    if len(sample_caches) == 0:
        return DynamicCache()

    num_layers = len(sample_caches[0].key_cache)
    out = DynamicCache()
    out.key_cache = []
    out.value_cache = []
    batch_size = len(sample_caches)

    for layer_idx in range(num_layers):
        layer_keys = [sample_caches[b].key_cache[layer_idx] for b in range(batch_size)]
        layer_vals = [sample_caches[b].value_cache[layer_idx] for b in range(batch_size)]
        if layer_keys[0] is None:
            out.key_cache.append(None)
            out.value_cache.append(None)
            continue
        _, heads, _, dim = layer_keys[0].shape
        max_len = max(int(k.shape[2]) for k in layer_keys)
        dtype_k = layer_keys[0].dtype
        dtype_v = layer_vals[0].dtype
        device = layer_keys[0].device
        packed_k = torch.zeros((batch_size, heads, max_len, dim), dtype=dtype_k, device=device)
        packed_v = torch.zeros((batch_size, heads, max_len, dim), dtype=dtype_v, device=device)
        for b in range(batch_size):
            cur_len = int(layer_keys[b].shape[2])
            packed_k[b, :, max_len - cur_len :, :] = layer_keys[b][0]
            packed_v[b, :, max_len - cur_len :, :] = layer_vals[b][0]
        out.key_cache.append(packed_k)
        out.value_cache.append(packed_v)
    out._seen_tokens = max(int(c.key_cache[0].shape[2]) for c in sample_caches if len(c.key_cache) > 0 and c.key_cache[0] is not None)
    return out



def _expand_dynamic_cache_batch(cache: Optional[DynamicCache], target_bs: int) -> Optional[DynamicCache]:
    """Expand a bs=1 DynamicCache to target_bs with independent storage (safe for in-place model forward)."""
    if cache is None:
        return None
    out = DynamicCache()
    out.key_cache = []
    out.value_cache = []
    for k, v in zip(cache.key_cache, cache.value_cache):
        if k is None:
            out.key_cache.append(None)
            out.value_cache.append(None)
            continue
        out.key_cache.append(k.expand(target_bs, -1, -1, -1).clone())
        out.value_cache.append(v.expand(target_bs, -1, -1, -1).clone())
    if hasattr(cache, "_seen_tokens"):
        out._seen_tokens = cache._seen_tokens
    return out



def _extract_valid_tokens(full_input_ids: torch.Tensor, full_attention_mask: torch.Tensor) -> torch.Tensor:
    valid_len = int(full_attention_mask.sum().item())
    seq_len_total = int(full_input_ids.numel())
    pad_left = max(0, seq_len_total - valid_len)
    return full_input_ids[pad_left : pad_left + valid_len]



def _extract_system_prompt_len(valid_input_ids: torch.Tensor, vision_start_id: int) -> int:
    starts = torch.nonzero(valid_input_ids == vision_start_id, as_tuple=False).squeeze(-1)
    if starts.numel() == 0:
        return 0
    return int(starts[0].item())



def _trim_stage_ranges_remove_system_prompt(stage_ranges: List[Tuple[int, int]], system_prompt_len: int) -> List[Tuple[int, int]]:
    trimmed: List[Tuple[int, int]] = []
    for stage_idx, (s, e) in enumerate(stage_ranges):
        ns = max(int(s), system_prompt_len)
        ne = int(e)
        if ne > ns:
            trimmed.append((ns, ne))
        else:
            _dbg(f"stage {stage_idx} became empty after removing system prompt: original=({s},{e}) system_prompt_len={system_prompt_len}")
    return trimmed



def _single_sample_video_grid(video_grid_thw: Optional[torch.Tensor]) -> Optional[Tuple[int, int, int]]:
    if video_grid_thw is None:
        return None
    vg = video_grid_thw
    if isinstance(vg, torch.Tensor):
        if vg.dim() == 2 and vg.size(0) >= 1 and vg.size(1) == 3:
            return int(vg[0, 0].item()), int(vg[0, 1].item()), int(vg[0, 2].item())
        if vg.dim() == 1 and vg.numel() == 3:
            return int(vg[0].item()), int(vg[1].item()), int(vg[2].item())
    return None



def _make_stage_video_grid_single_sample(stage_video_count: int, video_grid_thw_single: Optional[torch.Tensor], spatial_merge_size: int) -> Optional[torch.Tensor]:
    if stage_video_count <= 0 or video_grid_thw_single is None:
        return None
    thw = _single_sample_video_grid(video_grid_thw_single)
    if thw is None:
        return None
    _, h, w = thw
    llm_h = max(1, h // max(1, spatial_merge_size))
    llm_w = max(1, w // max(1, spatial_merge_size))
    tokens_per_ts = max(1, llm_h * llm_w)
    stage_t = max(1, stage_video_count // tokens_per_ts)
    device = video_grid_thw_single.device if isinstance(video_grid_thw_single, torch.Tensor) else None
    return torch.tensor([[stage_t, h, w]], dtype=torch.long, device=device)



def _slice_stage_pixel_values_single_sample(
    pixel_values_videos: Optional[torch.Tensor],
    start_video_token_idx: int,
    stage_video_count: int,
    spatial_merge_size: int,
) -> Optional[torch.Tensor]:
    if pixel_values_videos is None or stage_video_count <= 0:
        return None
    flat_start = int(start_video_token_idx) * (spatial_merge_size ** 2)
    flat_len = int(stage_video_count) * (spatial_merge_size ** 2)
    return pixel_values_videos[flat_start : flat_start + flat_len]



def _compute_body_positions_single_stage(
    body_ids: torch.Tensor,
    stage_video_count: int,
    base_offset: int,
    video_grid_thw_single: Optional[torch.Tensor],
    second_per_grid_ts_single: Optional[torch.Tensor],
    video_token_id: int,
    spatial_merge_size: int,
) -> Tuple[torch.Tensor, int]:
    if body_ids.numel() == 0:
        return torch.empty((3, 0), dtype=torch.long, device=body_ids.device), base_offset - 1

    body_ids_2d = body_ids.view(1, -1)
    body_attn = torch.ones((1, body_ids.numel()), dtype=torch.long, device=body_ids.device)
    stage_vg = _make_stage_video_grid_single_sample(stage_video_count, video_grid_thw_single, spatial_merge_size)
    if second_per_grid_ts_single is not None and stage_video_count > 0:
        stage_spg = second_per_grid_ts_single.view(1).to(body_ids.device)
    else:
        stage_spg = None

    pos_ids, _ = _qwen25vl_get_rope_index_3d_chunk(
        input_ids=body_ids_2d,
        attention_mask=body_attn,
        video_grid_thw=stage_vg.to(body_ids.device) if isinstance(stage_vg, torch.Tensor) else None,
        second_per_grid_ts=stage_spg,
        video_token_id=int(video_token_id),
        spatial_merge_size=spatial_merge_size,
        base_offsets=torch.tensor([base_offset], dtype=torch.long, device=body_ids.device),
    )
    max_pos = int(pos_ids[0, 0, :].max().item())
    return pos_ids[:, 0, :], max_pos



def _build_system_prompt_position_ids(system_prompt_len: int, device: torch.device) -> torch.Tensor:
    if system_prompt_len <= 0:
        return torch.empty((3, 0), dtype=torch.long, device=device)
    return torch.arange(system_prompt_len, dtype=torch.long, device=device).view(1, -1).expand(3, -1)



def _forward_system_prompt(
    model,
    system_prompt_ids: torch.Tensor,
    pad_token_id: int,
    spatial_merge_size: int,
) -> Tuple[Optional[DynamicCache], Optional[torch.Tensor]]:
    if system_prompt_ids.numel() == 0:
        _dbg("system prompt is empty; skip prompt prefill")
        return None, None

    device = system_prompt_ids.device
    prompt_ids = system_prompt_ids.view(1, -1)
    prompt_attn = torch.ones_like(prompt_ids, dtype=torch.long)
    prompt_pos = _build_system_prompt_position_ids(int(system_prompt_ids.numel()), device).unsqueeze(1)
    cache_position = torch.arange(int(system_prompt_ids.numel()), dtype=torch.long, device=device)
    _dbg(f"forward system prompt: prompt_len={system_prompt_ids.numel()}")
    outputs = model(
        input_ids=prompt_ids,
        attention_mask=prompt_attn,
        position_ids=prompt_pos,
        cache_position=cache_position,
        use_cache=True,
        return_dict=True,
        **_build_dummy_pv_for_zero3(_get_visual_owner(model), spatial_merge_size, device),
    )
    next_logits = outputs.logits[:, -1, :]
    next_logits = outputs.logits[:, -1, :]
    # DynamicCache 被原地更新，但此函数是独立 forward 无传入 cache，
    # 需要从 outputs 获取（这里 past_key_values 不会是 None，因为 use_cache=True 且无 DeepSpeed wrapper）
    return outputs.past_key_values, next_logits


def _normalize_optional_token_ids(token_ids: Optional[Union[List[int], torch.Tensor]], device: torch.device) -> Optional[torch.Tensor]:
    if token_ids is None:
        return None
    if isinstance(token_ids, torch.Tensor):
        return token_ids.to(device=device, dtype=torch.long).view(-1)
    if isinstance(token_ids, list) and len(token_ids) > 0:
        return torch.tensor(token_ids, dtype=torch.long, device=device).view(-1)
    return None


def _build_stage_ranges_by_summaries_and_suffix(
    full_input_ids_1: torch.Tensor,
    full_attention_mask_1: torch.Tensor,
    summary_token_ids: Optional[Union[List[int], torch.Tensor]],
    suffix_token_ids: Optional[Union[List[int], torch.Tensor]],
    enable_stage_yesno_debug: bool = False,
) -> Tuple[List[Tuple[int, int]], List[Dict[str, Any]]]:
    device = full_input_ids_1.device
    summary_ids = _normalize_optional_token_ids(summary_token_ids, device)
    suffix_ids = _normalize_optional_token_ids(suffix_token_ids, device)
    if summary_ids is None or suffix_ids is None or summary_ids.numel() == 0 or suffix_ids.numel() == 0:
        stage_ranges, _, _, _ = _build_stage_ranges_by_summaries(full_input_ids_1, full_attention_mask_1, summary_ids)
        return list(stage_ranges[0]), [{"gate_enabled": False, "summary_span": None, "suffix_span": None} for _ in stage_ranges[0]]

    valid_input_ids = _extract_valid_tokens(full_input_ids_1[0], full_attention_mask_1[0])
    summary_starts = _find_subseq_starts_1d(valid_input_ids, summary_ids)
    summary_len = int(summary_ids.numel())
    suffix_len = int(suffix_ids.numel())
    stage_ranges: List[Tuple[int, int]] = []
    stage_infos: List[Dict[str, Any]] = []
    prev_end = 0

    for summary_start in summary_starts:
        summary_start = int(summary_start)
        summary_end = summary_start + summary_len
        suffix_start = summary_end
        suffix_end = suffix_start + suffix_len
        if suffix_end > int(valid_input_ids.numel()) or not torch.equal(valid_input_ids[suffix_start:suffix_end], suffix_ids):
            raise ValueError(
                f"Suffix tokens not found immediately after summary: summary_span=({summary_start},{summary_end}) suffix_len={suffix_len}"
            )
        stage_ranges.append((prev_end, suffix_end))
        stage_infos.append(
            {
                "gate_enabled": True,
                "summary_span": (summary_start, summary_end),
                "suffix_span": (suffix_start, suffix_end),
            }
        )
        prev_end = suffix_end

    valid_len = int(valid_input_ids.numel())
    if prev_end < valid_len:
        stage_ranges.append((prev_end, valid_len))
        stage_infos.append({"gate_enabled": False, "summary_span": None, "suffix_span": None})

    _dbg_yesno(enable_stage_yesno_debug, f"stage_ranges={stage_ranges} stage_infos={stage_infos}")
    return stage_ranges, stage_infos


def _trim_stage_infos_remove_system_prompt(
    stage_ranges: List[Tuple[int, int]],
    stage_infos: List[Dict[str, Any]],
    system_prompt_len: int,
) -> Tuple[List[Tuple[int, int]], List[Dict[str, Any]]]:
    trimmed_ranges: List[Tuple[int, int]] = []
    trimmed_infos: List[Dict[str, Any]] = []
    for (s, e), info in zip(stage_ranges, stage_infos):
        ns = max(int(s), system_prompt_len)
        ne = int(e)
        if ne > ns:
            trimmed_ranges.append((ns, ne))
            trimmed_infos.append(info)
    return trimmed_ranges, trimmed_infos


def _compute_stage_yesno_logits(
    row_logits: torch.Tensor,
    row_start: int,
    suffix_span_local: Optional[Tuple[int, int]],
    yes_token_id: Optional[int],
    no_token_id: Optional[int],
) -> Optional[torch.Tensor]:
    if suffix_span_local is None or yes_token_id is None or no_token_id is None:
        return None
    suffix_last_abs = int(row_start + suffix_span_local[1] - 1)
    token_logits = row_logits[suffix_last_abs]
    return torch.stack([token_logits[int(yes_token_id)], token_logits[int(no_token_id)]], dim=0)


def _decide_stage_keep_mask_for_sample(
    gate_logits_yes_no_list: List[torch.Tensor],
    gate_labels: Optional[List[Optional[float]]] = None,
    enable_stage_gate_sampling: bool = False,
    stage_gate_sample_temperature: float = 1.0,
    min_candidate_stage: int = 1,
    max_candidate_stage: int = 1,
    enable_stage_yesno_debug: bool = False,
    anchor_selection_strategy: str = "centered",
) -> Tuple[List[bool], List[int], bool, int]:
    stage_count = len(gate_logits_yes_no_list)
    if stage_count == 0:
        return [], [], False, -1

    gate_logits = torch.stack([logits.float() for logits in gate_logits_yes_no_list], dim=0)
    gate_temp = max(float(stage_gate_sample_temperature), 1e-6)
    gate_diff_logits = (gate_logits[:, 0] - gate_logits[:, 1]) / gate_temp
    gate_yes_probs = torch.softmax(gate_diff_logits, dim=0)
    if enable_stage_gate_sampling:
        anchor_idx = int(torch.multinomial(gate_yes_probs, num_samples=1).item())
    else:
        anchor_idx = int(torch.argmax(gate_yes_probs).item())

    min_window = max(1, min(int(min_candidate_stage), stage_count))
    max_window = max(min_window, min(int(max_candidate_stage), stage_count))
    fallback_used = False

    positive_stage_indices: List[int] = []
    if gate_labels is not None:
        positive_stage_indices = [idx for idx, label in enumerate(gate_labels) if label is not None and float(label) > 0.0]

    if str(anchor_selection_strategy).lower() == "hybrid_yesno_topk":
        # Strategy B: start from argmax and expand on CONTIGUOUS POSITIVE
        # (yes-no > 0) neighbors, stopping only at the first non-positive
        # neighbor (natural termination; no artificial max cap). If the
        # positive block is smaller than min_window, fall back to the best
        # contiguous top-min_window block CONTAINING the argmax (by sum of
        # yes-no). Stage_count itself is the only hard upper bound — samples
        # whose yes-no is positive across the entire video will naturally
        # expand to the full video, which is the correct behavior for
        # "the whole video is relevant" cases.
        # max_candidate_stage is ignored in this strategy branch.
        raw_diff_logits = (gate_logits[:, 0] - gate_logits[:, 1])
        diffs_list = [float(x) for x in raw_diff_logits.view(-1).tolist()]
        lo = hi = anchor_idx
        # Step 1: expand on positive contiguous neighbors (only stop at non-positive)
        while lo - 1 >= 0 and diffs_list[lo - 1] > 0.0:
            lo -= 1
        while hi + 1 < stage_count and diffs_list[hi + 1] > 0.0:
            hi += 1
        # Step 2: fallback to anchor-centered contiguous block of size min_window
        if (hi - lo + 1) < min_window:
            k = min_window  # already clamped to <= stage_count
            lo = max(0, min(anchor_idx - k // 2, stage_count - k))
            hi = lo + k - 1
        window_start = lo
        window_end = hi + 1
    else:
        # Default: argmax-centered window of size max_window
        window_size = max_window
        window_start = max(0, min(anchor_idx - (window_size // 2), stage_count - window_size))
        window_end = window_start + window_size

    keep_list = [window_start <= idx < window_end for idx in range(stage_count)]
    action_list = [0 if keep else 1 for keep in keep_list]
    if enable_stage_yesno_debug:
        _dbg_yesno(
            True,
            f"stage-select strategy={anchor_selection_strategy} anchor_idx={anchor_idx} window_size={window_end - window_start} selected_window=({int(window_start)},{int(window_end)}) positive_stage_indices={positive_stage_indices} fallback_used={fallback_used} keep_list={keep_list} gate_yes_probs={gate_yes_probs.tolist()}",
        )
    return keep_list, action_list, fallback_used, anchor_idx


def _build_body_keep_mask_with_stage_gate(
    body_ids: torch.Tensor,
    vision_start_id: int,
    summary_token_ids: Optional[torch.Tensor],
    drop_the_summary_token: bool,
    summary_span_local: Optional[Tuple[int, int]],
    suffix_span_local: Optional[Tuple[int, int]],
    keep_summary: Optional[bool],
) -> torch.Tensor:
    body_len = int(body_ids.numel())
    device = body_ids.device
    if body_len == 0:
        return torch.zeros((0,), dtype=torch.bool, device=device)

    body_2d = body_ids.view(1, -1)
    body_attn = torch.ones((1, body_len), dtype=torch.long, device=device)
    if summary_token_ids is None:
        keep = create_keep_mask_drop_between_visionstart_and_visionend_for_timestamp(
            input_ids=body_2d,
            attention_mask=body_attn,
            vision_start_id=vision_start_id,
        )[0]
    else:
        keep = create_keep_mask_drop_between_visionstart_and_visionend(
            input_ids=body_2d,
            attention_mask=body_attn,
            vision_start_id=vision_start_id,
            summary_token_ids=summary_token_ids,
            drop_the_summary_token=drop_the_summary_token,
        )[0]

    if suffix_span_local is not None:
        keep = keep.clone()
        keep[suffix_span_local[0]:suffix_span_local[1]] = False
        if keep_summary is False and summary_span_local is not None:
            keep[summary_span_local[0]:summary_span_local[1]] = False
    return keep


def _build_body_cache_keep_mask_mask_only(
    body_ids: torch.Tensor,
    vision_start_id: int,
    summary_token_ids: Optional[torch.Tensor],
) -> torch.Tensor:
    body_len = int(body_ids.numel())
    device = body_ids.device
    if body_len == 0:
        return torch.zeros((0,), dtype=torch.bool, device=device)

    body_2d = body_ids.view(1, -1)
    body_attn = torch.ones((1, body_len), dtype=torch.long, device=device)
    if summary_token_ids is None:
        keep = create_keep_mask_drop_between_visionstart_and_visionend_for_timestamp(
            input_ids=body_2d,
            attention_mask=body_attn,
            vision_start_id=vision_start_id,
        )[0]
    else:
        keep = create_keep_mask_drop_between_visionstart_and_visionend(
            input_ids=body_2d,
            attention_mask=body_attn,
            vision_start_id=vision_start_id,
            summary_token_ids=summary_token_ids,
            drop_the_summary_token=False,
        )[0]
    return keep



def _project_span_through_keep_mask(
    span_local: Optional[Tuple[int, int]],
    keep_mask: torch.Tensor,
) -> Optional[Tuple[int, int]]:
    if span_local is None:
        return None
    start, end = int(span_local[0]), int(span_local[1])
    if end <= start:
        return None
    kept_positions = torch.nonzero(keep_mask, as_tuple=False).squeeze(-1)
    if kept_positions.numel() == 0:
        return None
    selected = ((kept_positions >= start) & (kept_positions < end)).nonzero(as_tuple=False).squeeze(-1)
    if selected.numel() == 0:
        return None
    kept_start = int(selected[0].item())
    kept_end = int(selected[-1].item()) + 1
    return (kept_start, kept_end)



def _resolve_stage_keep_summary(
    stage_segment: StageSegmentResult,
    forced_stage_keep_map: Optional[Dict[int, bool]] = None,
) -> Optional[bool]:
    if forced_stage_keep_map is not None and bool(stage_segment.gate_enabled):
        if int(stage_segment.stage_idx) not in forced_stage_keep_map:
            raise ValueError(f"Missing rollout gate decision for gated stage {int(stage_segment.stage_idx)}")
        return bool(forced_stage_keep_map[int(stage_segment.stage_idx)])
    return stage_segment.gate_keep_summary



def _build_stage_visibility_mask(
    stage_segment: StageSegmentResult,
    forced_stage_keep_map: Optional[Dict[int, bool]] = None,
) -> torch.Tensor:
    vis = torch.ones((int(stage_segment.kept_ids.numel()),), dtype=torch.long, device=stage_segment.kept_ids.device)
    if stage_segment.suffix_token_span is not None:
        s0, s1 = stage_segment.suffix_token_span
        vis[int(s0):int(s1)] = 0
    keep_summary = _resolve_stage_keep_summary(stage_segment, forced_stage_keep_map=forced_stage_keep_map)
    if keep_summary is False and stage_segment.summary_token_span is not None:
        s0, s1 = stage_segment.summary_token_span
        vis[int(s0):int(s1)] = 0
    return vis


def _build_gated_prefix_visibility_mask(
    stage_segments: List[StageSegmentResult],
    pre_tail_seq_len: int,
    device: torch.device,
    forced_stage_keep_map: Optional[Dict[int, bool]] = None,
) -> torch.Tensor:
    """构建 (1, pre_tail_seq_len) 的 visibility mask。
    默认全 1（system prompt 及非 gate 段全可见）；
    对 gate 段按 keep 决策 mask summary / suffix tokens。
    """
    vis = torch.ones((1, pre_tail_seq_len), dtype=torch.long, device=device)
    for seg in stage_segments:
        n = seg.cache_end - seg.cache_start
        if n <= 0:
            continue
        stage_vis = _build_stage_visibility_mask(seg, forced_stage_keep_map=forced_stage_keep_map)
        actual_n = min(n, int(stage_vis.numel()))
        vis[0, seg.cache_start : seg.cache_start + actual_n] = stage_vis[:actual_n]
    return vis


def _build_gated_prefix_visibility_mask_batch(
    stage_segments: List[StageSegmentResult],
    pre_tail_seq_len: int,
    device: torch.device,
    forced_stage_keep_maps: List[Optional[Dict[int, bool]]],
) -> torch.Tensor:
    """构建 (B, pre_tail_seq_len) 的 visibility mask。
    每个 batch item 用不同的 forced_stage_keep_map。
    """
    B = len(forced_stage_keep_maps)
    vis = torch.ones((B, pre_tail_seq_len), dtype=torch.long, device=device)
    for b, keep_map in enumerate(forced_stage_keep_maps):
        for seg in stage_segments:
            n = seg.cache_end - seg.cache_start
            if n <= 0:
                continue
            stage_vis = _build_stage_visibility_mask(seg, forced_stage_keep_map=keep_map)
            actual_n = min(n, int(stage_vis.numel()))
            vis[b, seg.cache_start : seg.cache_start + actual_n] = stage_vis[:actual_n]
    return vis


def _truncate_cache_to_len(cache: DynamicCache, seq_len: int) -> DynamicCache:
    """截取 cache 的前 seq_len 个位置，返回新 DynamicCache（.clone()）。"""
    new_cache = DynamicCache()
    for l in range(len(cache.key_cache)):
        new_cache.key_cache.append(cache.key_cache[l][:, :, :seq_len, :].clone())
        new_cache.value_cache.append(cache.value_cache[l][:, :, :seq_len, :].clone())
    new_cache._seen_tokens = seq_len
    return new_cache



def _stack_stage_yesno_outputs(
    stage_yesno_logits_list: List[torch.Tensor],
    stage_yesno_labels_list: List[float],
    stage_yesno_stage_indices_list: List[int],
    stage_yesno_keep_list: List[bool],
    stage_yesno_action_list: List[int],
    device: torch.device,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    if len(stage_yesno_logits_list) == 0:
        return (
            torch.empty((0, 2), dtype=torch.float32, device=device),
            torch.empty((0,), dtype=torch.float32, device=device),
            torch.empty((0,), dtype=torch.long, device=device),
            torch.empty((0,), dtype=torch.bool, device=device),
            torch.empty((0,), dtype=torch.long, device=device),
        )
    return (
        torch.stack(stage_yesno_logits_list, dim=0),
        torch.tensor(stage_yesno_labels_list, dtype=torch.float32, device=device),
        torch.tensor(stage_yesno_stage_indices_list, dtype=torch.long, device=device),
        torch.tensor(stage_yesno_keep_list, dtype=torch.bool, device=device),
        torch.tensor(stage_yesno_action_list, dtype=torch.long, device=device),
    )



def _staged_prefill_single_sample(
    model,
    full_input_ids_1: torch.Tensor,
    full_attention_mask_1: torch.Tensor,
    pad_token_id: int,
    video_token_id: int,
    vision_start_id: int,
    summary_token_ids: Optional[torch.Tensor],
    drop_the_summary_token: bool,
    spatial_merge_size: int,
    pixel_values_videos: Optional[torch.Tensor] = None,
    video_grid_thw: Optional[torch.Tensor] = None,
    second_per_grid_ts: Optional[torch.Tensor] = None,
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
    forced_stage_keep_map: Optional[Dict[int, bool]] = None,
    keep_anchor_vision_tokens: bool = False,
    short_moment_only: bool = False,
    keep_visible_vision_tokens: bool = False,
    vision_end_id: Optional[int] = None,
    anchor_selection_strategy: str = "centered",
    stage2_sample_detail: Optional[Dict[str, Any]] = None,
    stage2_vision_cache_mode: str = "anchor_positive_only",
) -> SingleSamplePrefillResult:
    device = full_input_ids_1.device
    valid_input_ids = _extract_valid_tokens(full_input_ids_1[0], full_attention_mask_1[0])
    _dbg(f"single-sample prefill start: valid_len={valid_input_ids.numel()}")

    if enable_stage_yesno_gate and summary_token_ids is not None and suffix_token_ids is not None:
        stage_ranges_1, stage_infos_1 = _build_stage_ranges_by_summaries_and_suffix(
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
    _dbg(f"raw stage ranges={stage_ranges_1}")

    # system_prompt_len 仅用于 debug 日志，不再影响 stage 切分或 forward
    system_prompt_len = _extract_system_prompt_len(valid_input_ids, vision_start_id)
    _dbg(f"system_prompt_len={system_prompt_len}")

    # stage_ranges_1 从 0 开始，包含 system prompt，第一个 stage 自然包含 system prompt tokens。

    if isinstance(stage_gt_labels, torch.Tensor):
        stage_gt_labels_list: Optional[List[int]] = [int(x) for x in stage_gt_labels.view(-1).tolist()]
    elif isinstance(stage_gt_labels, list):
        stage_gt_labels_list = [int(x) for x in stage_gt_labels]
    else:
        stage_gt_labels_list = None

    video_token_ids = torch.tensor([video_token_id], dtype=torch.long, device=device)
    stage_video_counts: List[int] = []
    for stage_idx, (s, e) in enumerate(stage_ranges_1):
        stage_count = _count_video_tokens_1d(valid_input_ids[s:e], video_token_ids)
        stage_video_counts.append(stage_count)
        _dbg(f"stage {stage_idx}: range=({s},{e}) body_len={e - s} video_tokens={stage_count}")

    max_pos_so_far = -1

    stage_segments: List[StageSegmentResult] = []
    stage_yesno_logits_list: List[torch.Tensor] = []
    stage_suffix_full_logits_list: List[torch.Tensor] = []  # diagnostic: full vocab logits at suffix last token
    stage_yesno_labels_list: List[float] = []
    stage_yesno_stage_indices_list: List[int] = []
    stage_yesno_keep_list: List[bool] = []
    stage_yesno_action_list: List[int] = []
    stage_video_offsets: List[int] = []
    consumed_video = 0
    for count in stage_video_counts:
        stage_video_offsets.append(consumed_video)
        consumed_video += int(count)
    _dbg(f"stage video offsets={stage_video_offsets} total_video_tokens={consumed_video}")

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
            _dbg_yesno(enable_stage_yesno_debug, f"defer final text-only stage={stage_idx} range=({s},{e})")
        else:
            raise ValueError(
                f"Mask-only variant expects only the final stage to be text-only, but stage {stage_idx} has no video tokens."
            )

    # --- Sequential stage processing with accumulated KV cache ---
    accumulated_cache = DynamicCache()  # 空 cache，system prompt 包含在第一个 stage 中
    accumulated_seq_len = 0
    last_stage_logits: Optional[torch.Tensor] = None  # 最后一个 stage 的 logits（用于 no-tail fallback）

    # Rolling best anchor vision KV tracking
    best_vision_kv: Optional[List[Tuple[torch.Tensor, torch.Tensor]]] = None
    best_vision_ids: Optional[torch.Tensor] = None
    best_vision_len: int = 0
    best_vision_diff: float = float('-inf')
    best_vision_stage_idx: int = -1

    # Visible vision KV sliding window cache (keep_visible_vision_tokens)
    visible_vision_cache: Dict[int, Tuple[List[Tuple[torch.Tensor, torch.Tensor]], torch.Tensor, int]] = {}
    stage_diffs: Dict[int, float] = {}  # stage_idx -> (yes_logit - no_logit)
    current_rolling_anchor_idx: int = -1
    num_parallel_stages = len(parallel_stage_indices)

    for stage_idx in parallel_stage_indices:
        s, e = stage_ranges_1[stage_idx]
        stage_info = stage_infos_1[stage_idx] if stage_idx < len(stage_infos_1) else {"gate_enabled": False, "summary_span": None, "suffix_span": None}
        body_ids = valid_input_ids[s:e]
        stage_video_count = int(stage_video_counts[stage_idx])
        stage_video_offset = int(stage_video_offsets[stage_idx])
        stage_vg = _make_stage_video_grid_single_sample(stage_video_count, video_grid_thw, spatial_merge_size)
        if second_per_grid_ts is not None and second_per_grid_ts.numel() > 0:
            stage_spg = second_per_grid_ts[0:1].to(device)
        else:
            stage_spg = None

        body_pos, stage_max_pos = _compute_body_positions_single_stage(
            body_ids=body_ids,
            stage_video_count=stage_video_count,
            base_offset=max_pos_so_far + 1,
            video_grid_thw_single=video_grid_thw,
            second_per_grid_ts_single=stage_spg,
            video_token_id=video_token_id,
            spatial_merge_size=spatial_merge_size,
        )
        if body_ids.numel() > 0:
            max_pos_so_far = max(max_pos_so_far, stage_max_pos)

        body_len = int(body_ids.numel())
        summary_span = stage_info.get("summary_span")
        suffix_span = stage_info.get("suffix_span")
        summary_span_local = None if summary_span is None else (int(summary_span[0] - s), int(summary_span[1] - s))
        suffix_span_local = None if suffix_span is None else (int(suffix_span[0] - s), int(suffix_span[1] - s))
        gate_label = None if stage_gt_labels_list is None or stage_idx >= len(stage_gt_labels_list) else float(stage_gt_labels_list[stage_idx])

        _dbg(
            f"stage {stage_idx} pre-forward: body_len={body_len} "
            f"video_count={stage_video_count} base_offset_start={(int(body_pos[0, 0].item()) if body_pos.numel() > 0 else 'NA')} "
            f"base_offset_end={(int(body_pos[0, -1].item()) if body_pos.numel() > 0 else 'NA')} "
            f"accumulated_seq_len={accumulated_seq_len}"
        )
        _dbg_yesno(
            enable_stage_yesno_debug,
            f"stage={stage_idx} gate_enabled={bool(stage_info.get('gate_enabled', False))} summary_local={summary_span_local} suffix_local={suffix_span_local} gate_label={gate_label if gate_label is None else f'{gate_label:.6f}'}",
        )

        if body_len == 0:
            _dbg(f"stage {stage_idx} has empty body, skipping")
            continue

        # --- Prepare bs=1 tensors for this stage ---
        combined_input_ids = body_ids.unsqueeze(0)  # (1, body_len)
        combined_position_ids = body_pos.unsqueeze(1)  # (3, body_len) -> (3, 1, body_len)

        # --- Multimodal kwargs ---
        stage_mm_kwargs: Dict[str, Any] = {}
        if stage_video_count > 0 and pixel_values_videos is not None:
            stage_pv = _slice_stage_pixel_values_single_sample(
                pixel_values_videos=pixel_values_videos,
                start_video_token_idx=stage_video_offset,
                stage_video_count=stage_video_count,
                spatial_merge_size=spatial_merge_size,
            )
            if stage_pv is not None:
                stage_mm_kwargs["pixel_values_videos"] = stage_pv.to(device)
                if stage_vg is not None:
                    stage_mm_kwargs["video_grid_thw"] = stage_vg.to(device)
                if stage_spg is not None:
                    stage_mm_kwargs["second_per_grid_ts"] = stage_spg.to(device)
                _dbg(f"stage {stage_idx} mm slice: pv_shape={tuple(stage_pv.shape)} vg={stage_vg.tolist() if stage_vg is not None else None}")
        if "pixel_values_videos" not in stage_mm_kwargs:
            stage_mm_kwargs.update(_build_dummy_pv_for_zero3(_get_visual_owner(model), spatial_merge_size, device))
            _dbg(f"stage {stage_idx} uses dummy pv")

        # --- Attention mask and cache_position relative to accumulated cache ---
        prefix_attn = torch.ones((1, accumulated_seq_len), dtype=torch.long, device=device)
        body_attn = torch.ones((1, body_len), dtype=torch.long, device=device)
        full_attention_mask = torch.cat([prefix_attn, body_attn], dim=1)
        cache_position = torch.arange(accumulated_seq_len, accumulated_seq_len + body_len, device=device, dtype=torch.long)
        _dbg_yesno(enable_stage_yesno_debug, f"stage={stage_idx} accumulated_cache_len={accumulated_seq_len}")

        # --- Forward pass with accumulated cache ---
        # Debug: print cache shape before forward
        if accumulated_cache is not None and len(getattr(accumulated_cache, 'key_cache', [])) > 0 and accumulated_cache.key_cache[0] is not None:
            _dbg(f"stage {stage_idx} pre-forward cache: layer0 key shape={tuple(accumulated_cache.key_cache[0].shape)} _seen_tokens={getattr(accumulated_cache, '_seen_tokens', 'N/A')}")
        _dbg(f"stage {stage_idx} input_ids shape={tuple(combined_input_ids.shape)} attn_mask shape={tuple(full_attention_mask.shape)} pos_ids shape={tuple(combined_position_ids.shape)} cache_pos=({int(cache_position[0].item())},{int(cache_position[-1].item())})")
        outputs_stage = model(
            input_ids=combined_input_ids,
            attention_mask=full_attention_mask,
            position_ids=combined_position_ids,
            past_key_values=accumulated_cache,
            cache_position=cache_position,
            use_cache=True,
            return_dict=True,
            **stage_mm_kwargs,
        )
        past_stage = accumulated_cache  # DynamicCache 被 model forward 原地更新，不从 outputs 取回
        last_stage_logits = outputs_stage.logits[:, -1, :]  # 记录最后一个 stage 的 logits
        _dbg(f"stage {stage_idx} forward done: logits_shape={tuple(outputs_stage.logits.shape)}")

        # --- Extract gate logits (row_idx=0 always, row_start=0 since no left-pad) ---
        gate_logits_yes_no = _compute_stage_yesno_logits(
            outputs_stage.logits[0],
            0,  # row_start: body starts at position 0 in the logits
            suffix_span_local,
            yes_token_id=yes_token_id,
            no_token_id=no_token_id,
        )
        gate_keep_summary = None

        if gate_logits_yes_no is not None:
            stage_yesno_logits_list.append(gate_logits_yes_no.float())
            # Save full vocab logits at suffix last token for diagnostics
            if suffix_span_local is not None:
                suffix_last_abs = int(suffix_span_local[1] - 1)
                stage_suffix_full_logits_list.append(outputs_stage.logits[0, suffix_last_abs].detach().float().cpu())
            stage_yesno_labels_list.append(-100.0 if gate_label is None else float(gate_label))
            stage_yesno_stage_indices_list.append(int(stage_idx))
            gate_probs = torch.softmax(gate_logits_yes_no.float(), dim=-1)
            _dbg_yesno(
                enable_stage_yesno_debug,
                f"stage={stage_idx} suffix_last_pos={suffix_span_local[1] - 1 if suffix_span_local is not None else 'NA'} yes_logit={float(gate_logits_yes_no[0].item()):.4f} no_logit={float(gate_logits_yes_no[1].item()):.4f} yes_prob={float(gate_probs[0].item()):.4f} no_prob={float(gate_probs[1].item()):.4f} gate_label={gate_label}",
            )

        # --- Extract anchor vision KV before prune (if enabled) ---
        if keep_anchor_vision_tokens and gate_logits_yes_no is not None and vision_end_id is not None:
            ve_pos_anchor = (body_ids == vision_end_id).nonzero(as_tuple=False).squeeze(-1)
            cur_vision_len = int(ve_pos_anchor[-1].item()) + 1 if ve_pos_anchor.numel() > 0 else 0
            if cur_vision_len > 0:
                cur_diff = float(gate_logits_yes_no[0].item()) - float(gate_logits_yes_no[1].item())
                stage_diffs[stage_idx] = cur_diff
                if cur_diff > best_vision_diff:
                    vision_kv_start = accumulated_seq_len  # forward 前的 cache len
                    vision_kv_end = vision_kv_start + cur_vision_len
                    num_layers = len(accumulated_cache.key_cache)
                    best_vision_diff = cur_diff
                    best_vision_len = cur_vision_len
                    best_vision_stage_idx = stage_idx
                    best_vision_ids = body_ids[:cur_vision_len].clone()
                    best_vision_kv = [
                        (accumulated_cache.key_cache[l][:, :, vision_kv_start:vision_kv_end, :].clone(),
                         accumulated_cache.value_cache[l][:, :, vision_kv_start:vision_kv_end, :].clone())
                        for l in range(num_layers)
                    ]
                    _dbg(f"stage {stage_idx} anchor vision KV saved: vision_len={cur_vision_len} diff={cur_diff:.4f}")

        # --- Visible vision KV sliding window maintenance (if enabled) ---
        if keep_visible_vision_tokens and gate_logits_yes_no is not None and vision_end_id is not None:
            ve_pos_vis = (body_ids == vision_end_id).nonzero(as_tuple=False).squeeze(-1)
            cur_vis_len = int(ve_pos_vis[-1].item()) + 1 if ve_pos_vis.numel() > 0 else 0
            if cur_vis_len > 0:
                cur_diff_vis = float(gate_logits_yes_no[0].item()) - float(gate_logits_yes_no[1].item())
                stage_diffs[stage_idx] = cur_diff_vis

                # Save this stage's vision KV
                vis_kv_start = accumulated_seq_len
                vis_kv_end = vis_kv_start + cur_vis_len
                _num_layers = len(accumulated_cache.key_cache)
                visible_vision_cache[stage_idx] = (
                    [(accumulated_cache.key_cache[l][:, :, vis_kv_start:vis_kv_end, :].clone(),
                      accumulated_cache.value_cache[l][:, :, vis_kv_start:vis_kv_end, :].clone())
                     for l in range(_num_layers)],
                    body_ids[:cur_vis_len].clone(),
                    cur_vis_len,
                )

                # Update rolling anchor
                if cur_diff_vis > best_vision_diff:
                    best_vision_diff = cur_diff_vis
                    current_rolling_anchor_idx = stage_idx

                # Anchor + contiguous positive neighbors (no fallback)
                _wlo = current_rolling_anchor_idx
                while _wlo - 1 >= 0 and stage_diffs.get(_wlo - 1, float('-inf')) > 0:
                    _wlo -= 1
                _whi = current_rolling_anchor_idx
                while _whi + 1 in stage_diffs and stage_diffs[_whi + 1] > 0:
                    _whi += 1
                # Evict stages outside window
                for _old_idx in list(visible_vision_cache.keys()):
                    if _old_idx < _wlo or _old_idx > _whi:
                        del visible_vision_cache[_old_idx]
                _dbg(f"stage {stage_idx} visible vision cache: window=[{_wlo},{_whi}] cached_stages={sorted(visible_vision_cache.keys())} rolling_anchor={current_rolling_anchor_idx}")

        # --- Stage2 pre-determined vision KV extraction (if enabled) ---
        if stage2_sample_detail is not None and vision_end_id is not None:
            ve_pos_s2 = (body_ids == vision_end_id).nonzero(as_tuple=False).squeeze(-1)
            cur_vis_len_s2 = int(ve_pos_s2[-1].item()) + 1 if ve_pos_s2.numel() > 0 else 0
            if cur_vis_len_s2 > 0:
                vis_kv_start_s2 = accumulated_seq_len
                vis_kv_end_s2 = vis_kv_start_s2 + cur_vis_len_s2
                _num_layers_s2 = len(accumulated_cache.key_cache)
                visible_vision_cache[stage_idx] = (
                    [(accumulated_cache.key_cache[l][:, :, vis_kv_start_s2:vis_kv_end_s2, :].clone(),
                      accumulated_cache.value_cache[l][:, :, vis_kv_start_s2:vis_kv_end_s2, :].clone())
                     for l in range(_num_layers_s2)],
                    body_ids[:cur_vis_len_s2].clone(),
                    cur_vis_len_s2,
                )
                _dbg(f"stage2 vision KV saved for stage {stage_idx}: vision_len={cur_vis_len_s2}")

        # --- Build body keep mask ---
        row_keep = _build_body_cache_keep_mask_mask_only(
            body_ids,
            vision_start_id=vision_start_id,
            summary_token_ids=summary_token_ids,
        )
        summary_span_kept = _project_span_through_keep_mask(summary_span_local, row_keep)
        suffix_span_kept = _project_span_through_keep_mask(suffix_span_local, row_keep)
        kept_num = int(row_keep.sum().item())
        _dbg_yesno(
            enable_stage_yesno_debug,
            f"stage={stage_idx} cache_keep={kept_num}/{body_len} summary_kept={summary_span_kept} suffix_kept={suffix_span_kept}",
        )

        # --- Prune: build full keep mask = [True * accumulated_seq_len] + body_keep_mask ---
        prefix_keep = torch.ones((1, accumulated_seq_len), dtype=torch.bool, device=device)
        body_keep_2d = row_keep.unsqueeze(0)  # (1, body_len)
        full_keep_mask = torch.cat([prefix_keep, body_keep_2d], dim=1)

        # Build placeholder IDs for pruning (only keep positions matter, not actual IDs)
        prefix_ids_placeholder = torch.full((1, accumulated_seq_len), pad_token_id, dtype=torch.long, device=device)
        full_ids_for_prune = torch.cat([prefix_ids_placeholder, combined_input_ids], dim=1)

        pruned_past, pruned_attn, pruned_ids = drop_positions_from_cache_variable_leftpad(
            past_stage,
            full_keep_mask,
            full_ids_for_prune,
            pad_token_id,
        )
        new_total_len = int(pruned_attn[0].sum().item())
        # Update _seen_tokens so next model forward writes KV at the correct position
        if hasattr(pruned_past, "_seen_tokens"):
            pruned_past._seen_tokens = new_total_len
        _dbg(f"stage {stage_idx} prune done: old_accumulated={accumulated_seq_len} new_total={new_total_len}")

        # --- Extract this stage's kept_cache from pruned result ---
        old_accumulated_seq_len = accumulated_seq_len
        total_cache_seq = pruned_past.key_cache[0].shape[2]
        kept_body_len = new_total_len - old_accumulated_seq_len
        if kept_body_len <= 0:
            _dbg(f"stage {stage_idx} kept_body_len={kept_body_len} after prune; skip append")
            accumulated_cache = pruned_past
            accumulated_seq_len = new_total_len
            continue

        kept_ids_stage = pruned_ids[0, -kept_body_len:].clone()
        kept_positions_stage = combined_position_ids[:, 0, row_keep].clone()
        _dbg(
            f"stage {stage_idx} pruned result: kept_body_len={kept_body_len} ids_shape={tuple(kept_ids_stage.shape)} "
            f"pos_start={int(kept_positions_stage[0, 0].item()) if kept_positions_stage.numel() > 0 else 'NA'} "
            f"pos_end={int(kept_positions_stage[0, -1].item()) if kept_positions_stage.numel() > 0 else 'NA'}"
        )
        stage_segments.append(
            StageSegmentResult(
                stage_idx=stage_idx,
                kept_ids=kept_ids_stage,
                kept_positions=kept_positions_stage,
                kept_cache=None,  # 不再存储 cache 片段
                cache_start=old_accumulated_seq_len,  # NEW
                cache_end=new_total_len,              # NEW
                gate_enabled=bool(stage_info.get("gate_enabled", False)),
                gate_keep_summary=gate_keep_summary,
                gate_label=gate_label,
                gate_logits_yes_no=gate_logits_yes_no,
                summary_token_span=summary_span_kept,
                suffix_token_span=suffix_span_kept,
                stage_time_range=stage_info.get("stage_time_range"),
            )
        )

        # --- Update accumulated cache for next stage ---
        accumulated_cache = pruned_past
        accumulated_seq_len = new_total_len
    stage_segments = sorted(stage_segments, key=lambda x: x.stage_idx)
    stage_yesno_fallback_used = False
    anchor_stage_idx = -1
    if forced_stage_keep_map is not None:
        stage_yesno_keep_list = [bool(forced_stage_keep_map[int(stage_idx)]) for stage_idx in stage_yesno_stage_indices_list]
        stage_yesno_action_list = [0 if keep else 1 for keep in stage_yesno_keep_list]
        for idx, keep in zip(stage_yesno_stage_indices_list, stage_yesno_keep_list):
            if bool(keep):
                anchor_stage_idx = int(idx)
                break
    else:
        stage_yesno_keep_list, stage_yesno_action_list, stage_yesno_fallback_used, anchor_stage_idx = _decide_stage_keep_mask_for_sample(
            gate_logits_yes_no_list=stage_yesno_logits_list,
            gate_labels=[None if float(label) < 0.0 else float(label) for label in stage_yesno_labels_list],
            enable_stage_gate_sampling=enable_stage_gate_sampling,
            stage_gate_sample_temperature=stage_gate_sample_temperature,
            min_candidate_stage=min_candidate_stage,
            max_candidate_stage=max_candidate_stage,
            enable_stage_yesno_debug=enable_stage_yesno_debug,
            anchor_selection_strategy=anchor_selection_strategy,
        )
    stage_keep_map = {
        int(stage_idx): bool(keep)
        for stage_idx, keep in zip(stage_yesno_stage_indices_list, stage_yesno_keep_list)
    }
    for seg in stage_segments:
        if bool(seg.gate_enabled) and int(seg.stage_idx) in stage_keep_map:
            seg.gate_keep_summary = bool(stage_keep_map[int(seg.stage_idx)])
    stage_yesno_logits, stage_yesno_labels, stage_yesno_stage_indices, stage_yesno_keep_mask, stage_yesno_actions = _stack_stage_yesno_outputs(
        stage_yesno_logits_list,
        stage_yesno_labels_list,
        stage_yesno_stage_indices_list,
        stage_yesno_keep_list,
        stage_yesno_action_list,
        device=device,
    )
    _dbg(f"total kept stage segments={[(seg.stage_idx, int(seg.kept_ids.numel())) for seg in stage_segments]}")
    _dbg_yesno(
        enable_stage_yesno_debug,
        f"stage_yesno_logits_shape={tuple(stage_yesno_logits.shape)} stage_yesno_labels={stage_yesno_labels.tolist()} stage_yesno_keep={stage_yesno_keep_mask.tolist()} stage_yesno_actions={stage_yesno_actions.tolist()}",
    )

    # --- Append vision KV to accumulated cache ---
    anchor_vision_len_final = 0
    cached_visual_stage_indices: List[int] = []

    # --- Stage2 pre-determined vision KV cache mode ---
    if stage2_sample_detail is not None and visible_vision_cache:
        # Use pre-determined stage types from stage1 export to control vision KV retention.
        # IMPORTANT: stage2_sample_detail["stages"] contains the original global stage_idx
        # (e.g., 22,23,24), but after frame-slicing the video is re-segmented and the
        # parallel_stage_indices in this function are local (0,1,2,...).
        # We map by POSITION: the i-th entry in stage2_sample_detail["stages"] corresponds
        # to the i-th parallel stage (parallel_stage_indices[i]) in the cropped video.
        _s2_stages = stage2_sample_detail.get("stages", [])
        # Build local_stage_idx -> type mapping by positional correspondence
        _s2_local_type_map: Dict[int, str] = {}
        for _pos, _local_sidx in enumerate(parallel_stage_indices):
            if _pos < len(_s2_stages):
                _s2_local_type_map[_local_sidx] = str(_s2_stages[_pos].get("type", "supplementary"))
            else:
                _s2_local_type_map[_local_sidx] = "supplementary"
        _dbg(f"stage2 local_type_map={_s2_local_type_map} (parallel_stages={parallel_stage_indices}, detail_stages={len(_s2_stages)})")

        if stage2_vision_cache_mode == "none":
            # Discard all vision KV
            visible_vision_cache.clear()
            _dbg(f"stage2 vision_cache_mode=none: discarded all vision KV")
        elif stage2_vision_cache_mode == "all":
            # Keep all — no filtering needed
            _dbg(f"stage2 vision_cache_mode=all: keeping all {len(visible_vision_cache)} stages' vision KV")
        elif stage2_vision_cache_mode == "anchor_positive_only":
            # Only keep anchor + positive stages, discard supplementary
            _to_remove = []
            for _sidx in list(visible_vision_cache.keys()):
                _stype = _s2_local_type_map.get(_sidx, "supplementary")
                if _stype == "supplementary":
                    _to_remove.append(_sidx)
            for _sidx in _to_remove:
                del visible_vision_cache[_sidx]
            _dbg(f"stage2 vision_cache_mode=anchor_positive_only: kept={sorted(visible_vision_cache.keys())} removed={_to_remove}")
        else:
            _dbg(f"stage2 unknown vision_cache_mode={stage2_vision_cache_mode}, keeping all")

        # Now append whatever remains in visible_vision_cache (reuse same logic as keep_visible_vision_tokens)
        if visible_vision_cache:
            _vis_ids_parts: List[torch.Tensor] = []
            _vis_total_len = 0
            num_layers = len(accumulated_cache.key_cache)
            for _vis_idx in sorted(visible_vision_cache.keys()):
                _kv_list, _v_ids, _v_len = visible_vision_cache[_vis_idx]
                for l in range(num_layers):
                    _kt, _vt = _kv_list[l]
                    accumulated_cache.key_cache[l] = torch.cat(
                        [accumulated_cache.key_cache[l], _kt], dim=2)
                    accumulated_cache.value_cache[l] = torch.cat(
                        [accumulated_cache.value_cache[l], _vt], dim=2)
                _vis_ids_parts.append(_v_ids)
                _vis_total_len += _v_len
            accumulated_cache._seen_tokens = accumulated_seq_len + _vis_total_len
            accumulated_seq_len += _vis_total_len
            anchor_vision_len_final = _vis_total_len
            cached_visual_stage_indices = sorted(int(stage_idx) for stage_idx in visible_vision_cache)
            best_vision_ids = torch.cat(_vis_ids_parts, dim=0) if _vis_ids_parts else None
            _dbg(f"stage2 vision KV appended: total_len={_vis_total_len} stages={sorted(visible_vision_cache.keys())} new_accumulated_seq_len={accumulated_seq_len}")
        else:
            _dbg(f"stage2 no vision KV to append (all discarded)")

    elif keep_visible_vision_tokens and visible_vision_cache:
        # Append vision KV from all visible (kept) stages in order
        _vis_ids_parts: List[torch.Tensor] = []
        _vis_total_len = 0
        num_layers = len(accumulated_cache.key_cache)
        for _vis_idx in sorted(visible_vision_cache.keys()):
            # visible_vision_cache already filtered to anchor + contiguous positive stages
            _kv_list, _v_ids, _v_len = visible_vision_cache[_vis_idx]
            for l in range(num_layers):
                _kt, _vt = _kv_list[l]
                accumulated_cache.key_cache[l] = torch.cat(
                    [accumulated_cache.key_cache[l], _kt], dim=2)
                accumulated_cache.value_cache[l] = torch.cat(
                    [accumulated_cache.value_cache[l], _vt], dim=2)
            _vis_ids_parts.append(_v_ids)
            _vis_total_len += _v_len
        accumulated_cache._seen_tokens = accumulated_seq_len + _vis_total_len
        accumulated_seq_len += _vis_total_len
        anchor_vision_len_final = _vis_total_len
        cached_visual_stage_indices = sorted(int(stage_idx) for stage_idx in visible_vision_cache)
        best_vision_ids = torch.cat(_vis_ids_parts, dim=0) if _vis_ids_parts else None
        _dbg(f"visible vision KV appended: total_len={_vis_total_len} stages={sorted(visible_vision_cache.keys())} new_accumulated_seq_len={accumulated_seq_len}")
    elif keep_anchor_vision_tokens and best_vision_kv is not None and best_vision_len > 0:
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
                _dbg(f"short_moment_only: positive_window={_positive_window_size} > 1 (stages {_wlo}~{_whi}), skip anchor vision KV append")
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
            cached_visual_stage_indices = [int(best_vision_stage_idx)]
            _dbg(f"anchor vision KV appended: vision_len={best_vision_len} best_vision_diff={best_vision_diff:.4f} new_accumulated_seq_len={accumulated_seq_len}")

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
            prefix_visibility = _build_gated_prefix_visibility_mask(
                stage_segments, original_pre_tail_len, device)
            # 追加 anchor vision 的 visibility (全 1)
            if anchor_vision_len_final > 0:
                anchor_vis = torch.ones((1, anchor_vision_len_final), dtype=torch.long, device=device)
                prefix_visibility = torch.cat([prefix_visibility, anchor_vis], dim=1)
            tail_attn = torch.ones((1, tail_ids.numel()), dtype=torch.long, device=device)
            full_attention_mask = torch.cat([prefix_visibility, tail_attn], dim=1)
            cache_position = torch.arange(
                pre_tail_seq_len, pre_tail_seq_len + tail_ids.numel(), device=device, dtype=torch.long)
            _dbg_yesno(
                enable_stage_yesno_debug,
                f"tail forward inline: prefix_len={pre_tail_seq_len} anchor_vision_len={anchor_vision_len_final} tail_len={int(tail_ids.numel())} visible_prefix={int(prefix_visibility.sum().item())}",
            )

            outputs_tail = model(
                input_ids=tail_ids.unsqueeze(0),
                attention_mask=full_attention_mask,
                past_key_values=accumulated_cache,
                position_ids=tail_pos.unsqueeze(1),
                cache_position=cache_position,
                use_cache=True,
                return_dict=True,
                **_build_dummy_pv_for_zero3(_get_visual_owner(model), spatial_merge_size, device),
            )
            next_logits = outputs_tail.logits[:, -1, :]

            # 构建 final_input_ids
            all_ids_parts = [seg.kept_ids for seg in stage_segments if seg.kept_ids.numel() > 0]
            if anchor_vision_len_final > 0 and best_vision_ids is not None:
                all_ids_parts.append(best_vision_ids)
            all_ids_parts.append(tail_ids)
            final_input_ids = torch.cat(all_ids_parts, dim=0).unsqueeze(0)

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
                anchor_stage_idx=anchor_stage_idx,
                stage_yesno_fallback_used=stage_yesno_fallback_used,
                stage_suffix_full_logits=stage_suffix_full_logits_list if len(stage_suffix_full_logits_list) > 0 else None,
                anchor_vision_len=anchor_vision_len_final,
                cached_visual_stage_indices=cached_visual_stage_indices,
            )

    # No-tail fallback: 用主循环最后一个 stage 的 logits
    if last_stage_logits is None:
        raise ValueError("No stage was processed and no tail stage found.")

    all_ids_parts = [seg.kept_ids for seg in stage_segments if seg.kept_ids.numel() > 0]
    if anchor_vision_len_final > 0 and best_vision_ids is not None:
        all_ids_parts.append(best_vision_ids)
    final_input_ids = torch.cat(all_ids_parts, dim=0).unsqueeze(0) if all_ids_parts else torch.empty((1, 0), dtype=torch.long, device=device)
    prefix_visibility = _build_gated_prefix_visibility_mask(stage_segments, original_pre_tail_len, device)
    if anchor_vision_len_final > 0:
        anchor_vis = torch.ones((1, anchor_vision_len_final), dtype=torch.long, device=device)
        prefix_visibility = torch.cat([prefix_visibility, anchor_vis], dim=1)
    final_attention_mask = prefix_visibility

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
        stage_yesno_actions=stage_yesno_actions,
        anchor_stage_idx=anchor_stage_idx,
        stage_yesno_fallback_used=stage_yesno_fallback_used,
        stage_suffix_full_logits=stage_suffix_full_logits_list if len(stage_suffix_full_logits_list) > 0 else None,
        anchor_vision_len=anchor_vision_len_final,
        cached_visual_stage_indices=cached_visual_stage_indices,
    )

def drop_positions_from_cache_variable_leftpad(
    past_key_values,
    keep_mask_2d: torch.Tensor,
    input_ids: torch.Tensor,
    pad_token_id: int,
):
    from sumground.modeling.my_qwen_function_v6 import drop_positions_from_cache_variable_leftpad as _base_drop

    return _base_drop(past_key_values, keep_mask_2d, input_ids, pad_token_id)



def _sample(
    self,
    input_ids: torch.LongTensor,
    logits_processor: LogitsProcessorList,
    stopping_criteria: StoppingCriteriaList,
    generation_config: GenerationConfig,
    synced_gpus: bool,
    streamer: Optional["BaseStreamer"],
    **model_kwargs,
) -> Union[GenerateNonBeamOutput, torch.LongTensor]:
    pad_token_id = int(generation_config._pad_token_tensor)
    output_attentions = generation_config.output_attentions
    output_hidden_states = generation_config.output_hidden_states
    output_scores = generation_config.output_scores
    output_logits = generation_config.output_logits
    return_dict_in_generate = generation_config.return_dict_in_generate
    has_eos_stopping_criteria = any(hasattr(c, "eos_token_id") for c in stopping_criteria)

    summary_token_ids = model_kwargs.get("summary_token_ids")
    bs = int(input_ids.shape[0])
    if summary_token_ids is not None:
        if isinstance(summary_token_ids, torch.Tensor) and summary_token_ids.dim() == 1:
            summary_token_ids = [summary_token_ids.to(input_ids.device)] * bs
        elif isinstance(summary_token_ids, list) and len(summary_token_ids) > 0 and isinstance(summary_token_ids[0], int):
            summary_token_ids = [torch.tensor(summary_token_ids, dtype=torch.long, device=input_ids.device)] * bs

    drop_the_summary_token = model_kwargs.get("drop_the_summary_token", False)
    video_token_id = int(model_kwargs["video_token_id"])
    suffix_token_ids = model_kwargs.get("suffix_token_ids")
    enable_stage_yesno_gate = bool(model_kwargs.get("enable_stage_yesno_gate", False))
    yes_token_id = model_kwargs.get("yes_token_id")
    no_token_id = model_kwargs.get("no_token_id")
    stage_gt_labels = model_kwargs.get("stage_gt_labels")
    min_candidate_stage = max(1, int(model_kwargs.get("min_candidate_stage", 1) or 1))
    max_candidate_stage = max(min_candidate_stage, int(model_kwargs.get("max_candidate_stage", min_candidate_stage) or min_candidate_stage))
    enable_stage_gate_sampling = bool(model_kwargs.get("enable_stage_gate_sampling", False))
    stage_gate_sample_temperature = float(model_kwargs.get("stage_gate_sample_temperature", 1.0) or 1.0)
    enable_stage_yesno_debug = bool(model_kwargs.get("enable_stage_yesno_debug", False))
    keep_anchor_vision_tokens = bool(model_kwargs.get("keep_anchor_vision_tokens", False))
    short_moment_only = bool(model_kwargs.get("short_moment_only", False))
    keep_visible_vision_tokens = bool(model_kwargs.get("keep_visible_vision_tokens", False))
    vision_end_id = model_kwargs.get("vision_end_id", None)
    anchor_selection_strategy = str(model_kwargs.get("anchor_selection_strategy", "centered"))
    # Stage2 per-stage inference with pre-determined stage types
    stage2_per_sample_detail = model_kwargs.pop("stage2_per_sample_detail", None)
    stage2_vision_cache_mode = str(model_kwargs.pop("stage2_vision_cache_mode", "anchor_positive_only"))
    if vision_end_id is None and (keep_anchor_vision_tokens or keep_visible_vision_tokens or stage2_per_sample_detail is not None):
        vision_end_id = int(getattr(self.config, "vision_end_token_id", 151653))
    spatial_merge_size = int(getattr(getattr(self.config, "vision_config", None), "spatial_merge_size", 1) or 1)
    # k_stage_parallel is no longer used; pop it to avoid unexpected kwarg errors
    model_kwargs.pop("k_stage_parallel", None)
    _dbg(f"enter _sample: batch_size={bs}")
    try:
        setattr(self, "_last_rollout_gate_traces", None)
        setattr(self, "_last_prefill_prompt_length", None)
        setattr(self, "_last_prefill_prompt_lengths", None)
    except Exception:
        pass

    output_scores_tuple = () if (return_dict_in_generate and output_scores) else None
    raw_logits = () if (return_dict_in_generate and output_logits) else None
    decoder_attentions = () if (return_dict_in_generate and output_attentions) else None
    cross_attentions = () if (return_dict_in_generate and output_attentions) else None
    decoder_hidden_states = () if (return_dict_in_generate and output_hidden_states) else None

    if return_dict_in_generate and self.config.is_encoder_decoder:
        encoder_attentions = model_kwargs["encoder_outputs"].get("attentions") if output_attentions else None
        encoder_hidden_states = model_kwargs["encoder_outputs"].get("hidden_states") if output_hidden_states else None

    batch_size, cur_len = input_ids.shape
    this_peer_finished = False
    unfinished_sequences = torch.ones(batch_size, dtype=torch.long, device=input_ids.device)

    model_kwargs = self._get_initial_cache_position(input_ids, model_kwargs)
    model_forward = self.__call__
    if isinstance(model_kwargs.get("past_key_values"), Cache):
        is_compileable = model_kwargs["past_key_values"].is_compileable and self._supports_static_cache
        if getattr(self, "hf_quantizer", None) is not None:
            is_compileable &= self.hf_quantizer.is_compileable
        is_compileable = is_compileable and not generation_config.disable_compile
        if is_compileable and (self.device.type == "cuda" or generation_config.compile_config._compile_all_devices):
            os.environ["TOKENIZERS_PARALLELISM"] = "0"
            model_forward = self.get_compiled_call(generation_config.compile_config)

    is_prefill = True

    while self._has_unfinished_sequences(this_peer_finished, synced_gpus, device=input_ids.device):
        model_inputs = self.prepare_inputs_for_generation(input_ids, **model_kwargs)
        model_inputs.update({"output_attentions": output_attentions} if output_attentions else {})
        model_inputs.update({"output_hidden_states": output_hidden_states} if output_hidden_states else {})

        if is_prefill:
            full_input_ids = input_ids
            full_attention_mask = model_kwargs.get(
                "attention_mask",
                torch.ones_like(full_input_ids, dtype=torch.long, device=full_input_ids.device),
            )
            vision_start_id = int(self.config.vision_start_token_id)
            pixel_values_videos = model_kwargs.get("pixel_values_videos", None)
            video_grid_thw = model_kwargs.get("video_grid_thw", None)
            second_per_grid_ts = model_kwargs.get("second_per_grid_ts", None)

            if not isinstance(pixel_values_videos, torch.Tensor) or not isinstance(video_grid_thw, torch.Tensor):
                _dbg("fallback to base _sample because multimodal inputs missing")
                return _sample_v6_base(
                    self,
                    input_ids,
                    logits_processor,
                    stopping_criteria,
                    generation_config,
                    synced_gpus,
                    streamer,
                    **model_kwargs,
                )

            sample_results: List[SingleSamplePrefillResult] = []
            rollout_gate_traces: List[Dict[str, List[Union[int, bool]]]] = []
            pv_cursor = 0
            for b in range(batch_size):
                sample_input_ids = full_input_ids[b : b + 1]
                sample_attention_mask = full_attention_mask[b : b + 1]
                summary_ids_b = None if summary_token_ids is None else summary_token_ids[b]
                sample_valid_ids = _extract_valid_tokens(sample_input_ids[0], sample_attention_mask[0])
                sample_video_count = _count_video_tokens_1d(sample_valid_ids, torch.tensor([video_token_id], dtype=torch.long, device=sample_valid_ids.device))
                pv_len = sample_video_count * (spatial_merge_size ** 2)
                pv_sample = pixel_values_videos[pv_cursor : pv_cursor + pv_len].to(full_input_ids.device)
                pv_cursor += pv_len
                vg_sample = video_grid_thw[b : b + 1].to(full_input_ids.device)
                spg_sample = second_per_grid_ts[b : b + 1].to(full_input_ids.device) if isinstance(second_per_grid_ts, torch.Tensor) else None
                _dbg(f"sample {b}: valid_len={sample_valid_ids.numel()} sample_video_count={sample_video_count} pv_len={pv_len}")
                sample_result = _staged_prefill_single_sample(
                    model=self,
                    full_input_ids_1=sample_input_ids,
                    full_attention_mask_1=sample_attention_mask,
                    pad_token_id=pad_token_id,
                    video_token_id=video_token_id,
                    vision_start_id=vision_start_id,
                    summary_token_ids=summary_ids_b,
                    drop_the_summary_token=drop_the_summary_token,
                    spatial_merge_size=spatial_merge_size,
                    pixel_values_videos=pv_sample,
                    video_grid_thw=vg_sample,
                    second_per_grid_ts=spg_sample,
                    suffix_token_ids=suffix_token_ids,
                    enable_stage_yesno_gate=enable_stage_yesno_gate,
                    yes_token_id=yes_token_id,
                    no_token_id=no_token_id,
                    stage_gt_labels=stage_gt_labels,
                    enable_stage_gate_sampling=enable_stage_gate_sampling,
                    stage_gate_sample_temperature=stage_gate_sample_temperature,
                    min_candidate_stage=min_candidate_stage,
                    max_candidate_stage=max_candidate_stage,
                    enable_stage_yesno_debug=enable_stage_yesno_debug,
                    keep_anchor_vision_tokens=keep_anchor_vision_tokens,
                    short_moment_only=short_moment_only,
                    keep_visible_vision_tokens=keep_visible_vision_tokens,
                    vision_end_id=vision_end_id,
                    anchor_selection_strategy=anchor_selection_strategy,
                    stage2_sample_detail=(stage2_per_sample_detail[b] if stage2_per_sample_detail is not None and b < len(stage2_per_sample_detail) else None),
                    stage2_vision_cache_mode=stage2_vision_cache_mode,
                )
                sample_results.append(sample_result)
                rollout_gate_traces.append(_build_rollout_gate_trace(sample_result))
                _dbg(
                    f"sample {b} result: final_len={sample_result.final_input_ids.shape[1]} "
                    f"max_pos_so_far={sample_result.max_pos_so_far} stage_segments={[(seg.stage_idx, int(seg.kept_ids.numel())) for seg in sample_result.stage_segments]}"
                )

            try:
                setattr(self, "_last_rollout_gate_traces", rollout_gate_traces)
            except Exception:
                pass

            sample_prompt_lengths = [int(r.final_input_ids.shape[1]) for r in sample_results]
            max_prompt_len = max(sample_prompt_lengths)
            try:
                setattr(self, "_last_prefill_prompt_length", int(max_prompt_len))
                setattr(self, "_last_prefill_prompt_lengths", sample_prompt_lengths)
            except Exception:
                pass
            packed_input_ids = torch.full((batch_size, max_prompt_len), pad_token_id, dtype=torch.long, device=input_ids.device)
            packed_attention_mask = torch.zeros((batch_size, max_prompt_len), dtype=torch.long, device=input_ids.device)
            packed_next_logits = torch.stack([r.next_logits[0] for r in sample_results], dim=0)
            packed_caches = _pack_caches_leftpad([r.final_cache for r in sample_results])
            max_pos_tensor = torch.tensor([r.max_pos_so_far for r in sample_results], dtype=torch.long, device=input_ids.device)

            for b, result in enumerate(sample_results):
                cur_len_b = int(result.final_input_ids.shape[1])
                packed_input_ids[b, max_prompt_len - cur_len_b :] = result.final_input_ids[0]
                packed_attention_mask[b, max_prompt_len - cur_len_b :] = result.final_attention_mask[0]
                _dbg_yesno(
                    enable_stage_yesno_debug,
                    f"pack sample {b}: cur_len={cur_len_b} left_pad={max_prompt_len - cur_len_b} visible_prompt={int(result.final_attention_mask.sum().item())}",
                )

            model_kwargs["past_key_values"] = packed_caches
            model_kwargs["attention_mask"] = packed_attention_mask
            input_ids = packed_input_ids
            cur_len = input_ids.shape[1]

            if generation_config.max_new_tokens is not None:
                new_max_len = int(input_ids.size(1)) + int(generation_config.max_new_tokens)
                generation_config.max_length = new_max_len
                for sc in stopping_criteria:
                    if isinstance(sc, MaxLengthCriteria):
                        sc.max_length = new_max_len

            _drop_mm_inputs_after_prefill(model_kwargs)
            rope_deltas = (max_pos_tensor + 1 - max_prompt_len).view(batch_size, 1).to(dtype=torch.long, device=input_ids.device)
            model_kwargs["rope_deltas"] = rope_deltas
            if hasattr(self, "rope_deltas"):
                try:
                    self.rope_deltas = rope_deltas
                except Exception:
                    pass
            model_kwargs["cache_position"] = torch.arange(max_prompt_len, device=input_ids.device, dtype=torch.long)
            outputs = ModelOutput()
            outputs["past_key_values"] = packed_caches
            outputs["logits"] = packed_next_logits.unsqueeze(1)
            _dbg(f"prefill finalized: max_prompt_len={max_prompt_len} rope_deltas={rope_deltas.view(-1).tolist()}")

            model_kwargs.pop("video_token_id")
            model_kwargs.pop("summary_token_ids")
            model_kwargs.pop("drop_the_summary_token")
            model_kwargs.pop("suffix_token_ids", None)
            model_kwargs.pop("enable_stage_yesno_gate", None)
            model_kwargs.pop("yes_token_id", None)
            model_kwargs.pop("no_token_id", None)
            model_kwargs.pop("stage_gt_labels", None)
            model_kwargs.pop("min_candidate_stage", None)
            model_kwargs.pop("max_candidate_stage", None)
            model_kwargs.pop("enable_stage_gate_sampling", None)
            model_kwargs.pop("stage_gate_sample_temperature", None)
            model_kwargs.pop("enable_stage_yesno_debug", None)
            model_kwargs.pop("keep_anchor_vision_tokens", None)
            model_kwargs.pop("short_moment_only", None)
            model_kwargs.pop("keep_visible_vision_tokens", None)
            model_kwargs.pop("vision_end_id", None)
            model_kwargs.pop("anchor_selection_strategy", None)
            is_prefill = False
        else:
            outputs = model_forward(**model_inputs, return_dict=True)

        model_kwargs = self._update_model_kwargs_for_generation(
            outputs, model_kwargs, is_encoder_decoder=self.config.is_encoder_decoder
        )
        if synced_gpus and this_peer_finished:
            continue

        next_token_logits = outputs.logits[:, -1, :].clone().float().to(input_ids.device)
        next_token_scores = logits_processor(input_ids, next_token_logits)

        if return_dict_in_generate:
            if output_scores:
                output_scores_tuple += (next_token_scores,)
            if output_logits:
                raw_logits += (next_token_logits,)
            if output_attentions:
                decoder_attentions += (
                    (outputs.decoder_attentions,) if self.config.is_encoder_decoder else (outputs.attentions,)
                )
                if self.config.is_encoder_decoder:
                    cross_attentions += (outputs.cross_attentions,)
            if output_hidden_states:
                decoder_hidden_states += (
                    (outputs.decoder_hidden_states,) if self.config.is_encoder_decoder else (outputs.hidden_states,)
                )

        if generation_config.do_sample:
            probs = nn.functional.softmax(next_token_scores, dim=-1)
            next_tokens = torch.multinomial(probs, num_samples=1).squeeze(1)
        else:
            next_tokens = torch.argmax(next_token_scores, dim=-1)

        if has_eos_stopping_criteria:
            next_tokens = next_tokens * unfinished_sequences + pad_token_id * (1 - unfinished_sequences)

        input_ids = torch.cat([input_ids, next_tokens[:, None]], dim=-1)
        if streamer is not None:
            streamer.put(next_tokens.cpu())

        unfinished_sequences = unfinished_sequences & ~stopping_criteria(input_ids, output_scores_tuple)
        this_peer_finished = unfinished_sequences.max() == 0
        cur_len += 1
        del outputs

    if streamer is not None:
        streamer.end()

    if return_dict_in_generate:
        if self.config.is_encoder_decoder:
            return GenerateEncoderDecoderOutput(
                sequences=input_ids,
                scores=output_scores_tuple,
                logits=raw_logits,
                encoder_attentions=encoder_attentions,
                encoder_hidden_states=encoder_hidden_states,
                decoder_attentions=decoder_attentions,
                cross_attentions=cross_attentions,
                decoder_hidden_states=decoder_hidden_states,
                past_key_values=model_kwargs.get("past_key_values"),
            )
        return GenerateDecoderOnlyOutput(
            sequences=input_ids,
            scores=output_scores_tuple,
            logits=raw_logits,
            attentions=decoder_attentions,
            hidden_states=decoder_hidden_states,
            past_key_values=model_kwargs.get("past_key_values"),
        )
    return input_ids



def replace_sample_k_stage_parallel():
    transformers.generation.utils.GenerationMixin._sample = _sample
    transformers.models.qwen2_5_vl.modeling_qwen2_5_vl.Qwen2_5_VLForConditionalGeneration._get_image_nums_and_video_nums = _get_image_nums_and_video_nums
