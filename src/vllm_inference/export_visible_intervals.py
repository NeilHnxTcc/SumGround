"""Export per-sample visible time intervals from stage1 anchor-gate eval outputs.

Usage:
    python src/vllm_inference/export_visible_intervals.py \
        --input_dir logs/eval/<STAGE1_MODEL>/<DATASET>/<SPLIT> \
        --output_path logs/visible_intervals/<STAGE1_MODEL>/<DATASET>/<SPLIT>/visible_intervals.json \
        [--pattern 'tg_*_*.jsonl']

Reads all jsonl files matching `pattern` in `input_dir`, for each sample whose
`anchor_stats` field contains `visible_stages` + `stage_time_ranges`, merges the
visible stages' time ranges into a single [t_start, t_end] interval (visible
stages form a contiguous window centered on the argmax anchor, so min/max of
their ranges is sufficient and guaranteed contiguous).

Output is a JSON dict:
    {"<qid>": [t_start_sec, t_end_sec], ...}

Additionally exports a detailed per-stage JSON (visible_stages_detail.json)
alongside the output_path with per-stage type annotations:
    {"<qid>": {"visible_interval": [t_s, t_e], "stages": [...]}}

Samples with null `anchor_stats`, empty `visible_stages`, or missing
`stage_time_ranges` are skipped (they will fall back to full-video inference in
stage 2).
"""

import argparse
import glob
import json
import os


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--input_dir", type=str, required=True,
                   help="Stage1 eval output dir (contains tg_*_*.jsonl).")
    p.add_argument("--output_path", type=str, required=True,
                   help="Where to write visible_intervals.json.")
    p.add_argument("--pattern", type=str, default="tg_*_*.jsonl",
                   help="Glob pattern for jsonl files (default tg_*_*.jsonl).")
    return p.parse_args()


def extract_interval(anchor_stats):
    """Return [t_start, t_end] or None if unavailable / malformed."""
    if not isinstance(anchor_stats, dict):
        return None
    visible_stages = anchor_stats.get("visible_stages")
    stage_time_ranges = anchor_stats.get("stage_time_ranges")
    if not isinstance(visible_stages, list) or len(visible_stages) == 0:
        return None
    if not isinstance(stage_time_ranges, list) or len(stage_time_ranges) == 0:
        return None
    t_starts = []
    t_ends = []
    for idx in visible_stages:
        try:
            i = int(idx)
        except Exception:
            continue
        if 0 <= i < len(stage_time_ranges):
            rng = stage_time_ranges[i]
            if isinstance(rng, (list, tuple)) and len(rng) == 2:
                try:
                    t_starts.append(float(rng[0]))
                    t_ends.append(float(rng[1]))
                except Exception:
                    pass
    if not t_starts or not t_ends:
        return None
    return [float(min(t_starts)), float(max(t_ends))]


def extract_detailed_stages(anchor_stats):
    """Extract per-stage detail with type annotation from anchor_stats.

    Returns:
        dict with keys:
            "visible_interval": [t_start, t_end]
            "stages": list of dicts, each with:
                "stage_idx": int
                "time_range": [t_start, t_end]
                "type": "anchor" | "positive" | "supplementary"
                "yes_minus_no": float or None
        Or None if data is insufficient.

    Type determination logic:
        - anchor: stage_idx == selected_anchor_stage
        - positive: stage_idx != anchor AND yes_minus_no > 0
          (contiguous positive neighbor that was naturally included)
        - supplementary: in visible_stages but not anchor and not positive
          (included via min_window fallback)
    """
    if not isinstance(anchor_stats, dict):
        return None

    visible_stages = anchor_stats.get("visible_stages")
    stage_time_ranges = anchor_stats.get("stage_time_ranges")
    selected_anchor = anchor_stats.get("selected_anchor_stage")

    if not isinstance(visible_stages, list) or len(visible_stages) == 0:
        return None
    if not isinstance(stage_time_ranges, list) or len(stage_time_ranges) == 0:
        return None
    if selected_anchor is None:
        return None

    selected_anchor = int(selected_anchor)

    # Build a mapping from stage_idx -> yes_minus_no score
    # stage_indices_for_logits tells us which global stage indices have logits
    # yes_minus_no is aligned with stage_indices_for_logits
    stage_indices_for_logits = anchor_stats.get("stage_indices_for_logits", [])
    yes_minus_no_list = anchor_stats.get("yes_minus_no", [])

    score_map = {}  # stage_idx -> yes_minus_no
    if (isinstance(stage_indices_for_logits, list)
            and isinstance(yes_minus_no_list, list)
            and len(stage_indices_for_logits) == len(yes_minus_no_list)):
        for sidx, score in zip(stage_indices_for_logits, yes_minus_no_list):
            try:
                score_map[int(sidx)] = float(score)
            except (TypeError, ValueError):
                pass

    # Compute visible interval
    interval = extract_interval(anchor_stats)
    if interval is None:
        return None

    # Build per-stage detail for visible stages only
    stages_detail = []
    for idx in visible_stages:
        try:
            idx = int(idx)
        except (TypeError, ValueError):
            continue
        if idx < 0 or idx >= len(stage_time_ranges):
            continue

        rng = stage_time_ranges[idx]
        if not (isinstance(rng, (list, tuple)) and len(rng) == 2):
            continue

        try:
            time_range = [float(rng[0]), float(rng[1])]
        except (TypeError, ValueError):
            continue

        # Determine type
        score = score_map.get(idx, None)
        if idx == selected_anchor:
            stage_type = "anchor"
        elif score is not None and score > 0:
            stage_type = "positive"
        else:
            stage_type = "supplementary"

        stages_detail.append({
            "stage_idx": idx,
            "time_range": time_range,
            "type": stage_type,
            "yes_minus_no": score,
        })

    if not stages_detail:
        return None

    return {
        "visible_interval": interval,
        "stages": stages_detail,
    }


def main():
    args = parse_args()
    paths = sorted(glob.glob(os.path.join(args.input_dir, args.pattern)))
    if not paths:
        raise FileNotFoundError(
            f"No jsonl files matched {os.path.join(args.input_dir, args.pattern)}"
        )

    intervals = {}
    details = {}
    total = 0
    with_interval = 0
    with_detail = 0
    duplicates = 0
    for fp in paths:
        with open(fp, "r") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                try:
                    obj = json.loads(line)
                except Exception:
                    continue
                total += 1
                qid = obj.get("qid")
                if qid is None:
                    continue
                key = str(qid)

                anchor_stats = obj.get("anchor_stats")

                # Legacy interval export
                interval = extract_interval(anchor_stats)
                if interval is not None:
                    if key in intervals:
                        duplicates += 1
                    intervals[key] = interval
                    with_interval += 1

                # Detailed stages export
                detail = extract_detailed_stages(anchor_stats)
                if detail is not None:
                    details[key] = detail
                    with_detail += 1

    # Write legacy visible_intervals.json
    out_dir = os.path.dirname(args.output_path)
    if out_dir:
        os.makedirs(out_dir, exist_ok=True)
    with open(args.output_path, "w") as f:
        json.dump(intervals, f, indent=2)

    # Write detailed visible_stages_detail.json alongside
    detail_path = os.path.join(os.path.dirname(args.output_path),
                               "visible_stages_detail.json")
    with open(detail_path, "w") as f:
        json.dump(details, f, indent=2)

    print("=" * 60)
    print(f"[export-visible] input_dir         = {args.input_dir}")
    print(f"[export-visible] num_files         = {len(paths)}")
    print(f"[export-visible] total_samples     = {total}")
    print(f"[export-visible] with_interval     = {with_interval}")
    print(f"[export-visible] with_detail       = {with_detail}")
    print(f"[export-visible] duplicates (same qid across shards) = {duplicates}")
    print(f"[export-visible] unique_qids       = {len(intervals)}")
    print(f"[export-visible] written to        : {args.output_path}")
    print(f"[export-visible] detail written to : {detail_path}")


if __name__ == "__main__":
    main()
