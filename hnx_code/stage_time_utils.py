"""Stage time utilities for anchor-stage-gate eval analysis.

These helpers are COPIED (verbatim logic) from
`src/open_r1/trainer/grpo_trainer_video_hnx_v6_selective_grad_two_task_stage_gate_suffix_yesno_anchor_rl.py`
so that evaluation code can map GT time spans to stage indices without importing
the heavyweight training trainer module.

Keep this file in sync with the trainer whenever the stage-division logic changes.
"""

from typing import Any, Dict, List, Optional, Tuple


def _build_summary_insert_ids(num_segments: int, summary_num: int) -> List[int]:
    """Reproduce the summary insertion points used by the processor.

    Mirrors the logic in my_timelabel_function_v6_offset*/processor stage
    splitting: places `summary_num` summary anchors evenly over `num_segments`,
    returns the sorted list of frame indices right after which a summary is
    inserted. An empty list means no summary (single-stage video).
    """
    if summary_num is None or summary_num <= 0 or num_segments <= 0:
        return []
    cur_summary_num = min(int(summary_num), int(num_segments))
    if cur_summary_num <= 0:
        return []
    summary_interval = max(1, int(num_segments) // cur_summary_num)
    insert_ids = [max(0, int(num_segments) - 1 - j * summary_interval) for j in range(cur_summary_num)]
    return list(sorted(insert_ids))


def _build_stage_time_infos(
    num_segments: int,
    summary_num: int,
    second_per_grid_t: float,
    time_offset: float = 0.0,
) -> List[Dict[str, Any]]:
    """Compute the per-stage (time_range, gate_enabled) info for a single video.

    The last stage (block_id == len(insert_ids)) has `gate_enabled=False` because
    it has no trailing summary/suffix; anchor stage selection only ranges over
    gated stages. `time_range` is (t_start, t_end) in seconds, with `time_offset`
    applied to both ends.
    """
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
                "time_range": (
                    float(time_offset + frame_start * second_per_grid_t),
                    float(time_offset + frame_end * second_per_grid_t),
                ),
            }
        )
    return infos


def _normalize_gt_spans(solution: Any) -> List[Tuple[float, float]]:
    """Coerce a ground-truth timestamp into a list of (start, end) float tuples."""
    if isinstance(solution, list) and len(solution) > 0 and isinstance(solution[0], (list, tuple)):
        return [(float(seg[0]), float(seg[1])) for seg in solution]
    if isinstance(solution, (list, tuple)) and len(solution) >= 2:
        return [(float(solution[0]), float(solution[1]))]
    return []


def _compute_overlap_length(stage_range: Tuple[float, float], gt_spans: List[Tuple[float, float]]) -> float:
    """Total overlap in seconds between a single stage's time range and all GT spans."""
    stage_start, stage_end = stage_range
    overlap = 0.0
    for gt_start, gt_end in gt_spans:
        overlap += max(0.0, min(stage_end, gt_end) - max(stage_start, gt_start))
    return overlap


def build_gt_stage_indices(
    num_segments: int,
    summary_num: int,
    second_per_grid_t: float,
    solution: Any,
    time_offset: float = 0.0,
) -> Tuple[List[int], List[Dict[str, Any]]]:
    """Return (gt_stage_indices, stage_infos).

    `gt_stage_indices` contains stage indices whose time_range overlaps with any
    GT span AND are `gate_enabled` (last stage is excluded, matching the training
    convention where the tailing stage does not participate in yes/no scoring).
    """
    stage_infos = _build_stage_time_infos(num_segments, summary_num, second_per_grid_t, time_offset=time_offset)
    gt_spans = _normalize_gt_spans(solution)
    gt_stages: List[int] = []
    for info in stage_infos:
        if not info["gate_enabled"]:
            continue
        if _compute_overlap_length(info["time_range"], gt_spans) > 0.0:
            gt_stages.append(int(info["stage_idx"]))
    return gt_stages, stage_infos
