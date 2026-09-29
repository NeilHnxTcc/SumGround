from typing import Any, Iterable, Sequence


def combine_task_rewards(
    grounding_rewards: Any,
    association_rewards: Any,
    association_weight: float,
) -> Any:
    """Combine the two task rewards from the published SumGround objective."""
    return grounding_rewards + float(association_weight) * association_rewards


def context_covers_positive_stage(
    stage_values: Sequence[Any],
    summary_stage_indices: Iterable[int],
    cached_visual_stage_indices: Iterable[int] = (),
) -> bool:
    """Return whether any summary or cached visual stage overlaps the target."""
    stage_count = len(stage_values)
    context_indices = {
        int(stage_idx)
        for stage_idx in (*summary_stage_indices, *cached_visual_stage_indices)
        if 0 <= int(stage_idx) < stage_count
    }
    return any(float(stage_values[stage_idx]) > 0.0 for stage_idx in context_indices)
