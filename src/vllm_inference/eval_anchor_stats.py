"""Aggregate anchor-stage selection statistics from eval jsonl outputs.

Usage:
    python src/vllm_inference/eval_anchor_stats.py \
        --input_dir logs/eval/<MODEL_NAME>/<DATASET>/<SPLIT> \
        [--pattern 'tg_*_*.jsonl']

Reads all jsonl files matching `pattern` in `input_dir`, aggregates the
`anchor_stats` field written by evaluate.py, and prints hit-rate metrics plus
writes a summary to `anchor_stats.json` in `input_dir`.

Metrics:
    - anchor_in_gt_rate:      fraction of samples where argmax-selected anchor
                               is itself one of the GT stages (strictest).
    - visible_has_gt_rate:    fraction of samples where the visible window
                               contains at least one GT stage (loose).
    - visible_covers_gt_rate: fraction of samples where the visible window
                               covers ALL GT stages (completeness).
    - gt_in_tail_only_rate:   fraction where GT only falls into the non-gated
                               trailing stage (these samples are *unscorable*
                               by the gate, tracked separately).
    - fallback_used_rate:     fraction where the gate fell back to a default
                               selection (diagnostic; should be low).

Only samples with non-null `anchor_stats` are counted. A breakdown by
`num_candidate_stages` bucket is also emitted.
"""

import argparse
import glob
import json
import os
from collections import defaultdict


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--input_dir", type=str, required=True,
                   help="Directory containing the eval jsonl outputs "
                        "(e.g. logs/eval/<MODEL>/<DATASET>/<SPLIT>).")
    p.add_argument("--pattern", type=str, default="tg_*_*.jsonl",
                   help="Glob pattern for jsonl files (default tg_*_*.jsonl).")
    p.add_argument("--output_file", type=str, default=None,
                   help="Where to write the aggregated JSON summary. "
                        "Defaults to {input_dir}/anchor_stats.json.")
    return p.parse_args()


def _safe_rate(num, den):
    return (float(num) / float(den)) if den > 0 else None


def aggregate(input_dir, pattern):
    paths = sorted(glob.glob(os.path.join(input_dir, pattern)))
    if not paths:
        raise FileNotFoundError(f"No jsonl files matched {os.path.join(input_dir, pattern)}")

    total = 0
    with_stats = 0
    anchor_in_gt = 0
    visible_has_gt = 0
    visible_covers_gt = 0
    gt_in_tail_only = 0
    fallback_used = 0
    non_empty_gt = 0  # samples where gt_stages is non-empty (i.e. scorable)
    bucket_totals = defaultdict(int)
    bucket_visible_has_gt = defaultdict(int)
    bucket_anchor_in_gt = defaultdict(int)
    bucket_visible_covers_gt = defaultdict(int)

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
                stats = obj.get("anchor_stats")
                if stats is None:
                    continue
                with_stats += 1
                if bool(stats.get("gt_in_tail_only", False)):
                    gt_in_tail_only += 1
                if bool(stats.get("fallback_used", False)):
                    fallback_used += 1
                gt_stages = stats.get("gt_stages", []) or []
                if len(gt_stages) == 0:
                    continue  # not scorable (no gated GT stage for this sample)
                non_empty_gt += 1
                if bool(stats.get("anchor_in_gt", False)):
                    anchor_in_gt += 1
                if bool(stats.get("visible_has_gt", False)):
                    visible_has_gt += 1
                if bool(stats.get("visible_covers_gt", False)):
                    visible_covers_gt += 1

                # Bucket by num_candidate_stages
                nc = int(stats.get("num_candidate_stages", 0))
                if nc <= 2:
                    b = "cand<=2"
                elif nc <= 4:
                    b = "cand3-4"
                elif nc <= 8:
                    b = "cand5-8"
                else:
                    b = "cand>=9"
                bucket_totals[b] += 1
                if bool(stats.get("anchor_in_gt", False)):
                    bucket_anchor_in_gt[b] += 1
                if bool(stats.get("visible_has_gt", False)):
                    bucket_visible_has_gt[b] += 1
                if bool(stats.get("visible_covers_gt", False)):
                    bucket_visible_covers_gt[b] += 1

    summary = {
        "input_dir": input_dir,
        "num_files": len(paths),
        "total_samples": total,
        "samples_with_stats": with_stats,
        "samples_scorable": non_empty_gt,  # denominator for hit rates
        "gt_in_tail_only_rate": _safe_rate(gt_in_tail_only, with_stats),
        "fallback_used_rate": _safe_rate(fallback_used, with_stats),
        "anchor_in_gt_rate": _safe_rate(anchor_in_gt, non_empty_gt),
        "visible_has_gt_rate": _safe_rate(visible_has_gt, non_empty_gt),
        "visible_covers_gt_rate": _safe_rate(visible_covers_gt, non_empty_gt),
        "by_candidate_stage_bucket": {
            b: {
                "n": bucket_totals[b],
                "anchor_in_gt_rate": _safe_rate(bucket_anchor_in_gt[b], bucket_totals[b]),
                "visible_has_gt_rate": _safe_rate(bucket_visible_has_gt[b], bucket_totals[b]),
                "visible_covers_gt_rate": _safe_rate(bucket_visible_covers_gt[b], bucket_totals[b]),
            }
            for b in sorted(bucket_totals.keys())
        },
    }
    return summary


def main():
    args = parse_args()
    summary = aggregate(args.input_dir, args.pattern)
    out_path = args.output_file or os.path.join(args.input_dir, "anchor_stats.json")
    with open(out_path, "w") as f:
        json.dump(summary, f, indent=2)
    print("=" * 60)
    print(f"[anchor-stats] dir={args.input_dir}")
    print(f"  total_samples     = {summary['total_samples']}")
    print(f"  with_stats        = {summary['samples_with_stats']}")
    print(f"  scorable (gt!=[]) = {summary['samples_scorable']}")
    print(f"  gt_in_tail_only   = {summary['gt_in_tail_only_rate']}")
    print(f"  fallback_used     = {summary['fallback_used_rate']}")
    print(f"  anchor_in_gt      = {summary['anchor_in_gt_rate']}")
    print(f"  visible_has_gt    = {summary['visible_has_gt_rate']}")
    print(f"  visible_covers_gt = {summary['visible_covers_gt_rate']}")
    print("  by candidate_stage bucket:")
    for b, d in summary["by_candidate_stage_bucket"].items():
        print(f"    {b}: n={d['n']}  anchor={d['anchor_in_gt_rate']}  "
              f"has_gt={d['visible_has_gt_rate']}  covers={d['visible_covers_gt_rate']}")
    print(f"  -> written to: {out_path}")


if __name__ == "__main__":
    main()
