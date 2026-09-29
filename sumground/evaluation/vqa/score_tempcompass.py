"""
Score TempCompass multi-choice results.

Usage:
    python -m sumground.evaluation.vqa.score_tempcompass --result_dir sumground/evaluation/vqa/results/tempcompass/<run_name>

Or called programmatically:
    from sumground.evaluation.vqa.score_tempcompass import score_results
    score_results("sumground/evaluation/vqa/results/tempcompass/<run_name>")
"""

import argparse
import json
import os
import sys
from collections import defaultdict


def score_results(result_dir):
    """Read all JSONL result files in result_dir and print accuracy by dimension."""
    # Collect all records
    records = []
    for fname in sorted(os.listdir(result_dir)):
        if not fname.endswith(".jsonl"):
            continue
        with open(os.path.join(result_dir, fname)) as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                try:
                    records.append(json.loads(line))
                except Exception:
                    pass

    if not records:
        print(f"[score] No JSONL records found in {result_dir}")
        return {}

    # Per-dimension accuracy
    dim_correct = defaultdict(int)
    dim_total = defaultdict(int)
    total_correct = 0

    for r in records:
        pred = r.get("pred")
        target = r.get("target")
        dim = r.get("dimension", "unknown")

        correct = int(pred == target) if pred is not None else 0
        dim_correct[dim] += correct
        dim_total[dim] += 1
        total_correct += correct

    total = len(records)
    avg_acc = total_correct / total * 100 if total > 0 else 0.0

    print(f"\n{'='*50}")
    print(f"TempCompass Multi-Choice Results — {result_dir}")
    print(f"{'='*50}")
    print(f"{'Dimension':<30} {'Correct':>8} {'Total':>8} {'Acc':>8}")
    print(f"{'-'*50}")
    for dim in sorted(dim_total.keys()):
        acc = dim_correct[dim] / dim_total[dim] * 100
        print(f"{dim:<30} {dim_correct[dim]:>8} {dim_total[dim]:>8} {acc:>7.1f}%")
    print(f"{'-'*50}")
    print(f"{'Average':<30} {total_correct:>8} {total:>8} {avg_acc:>7.1f}%")
    print(f"{'='*50}\n")

    # Save scores.json
    scores = {dim: round(dim_correct[dim] / dim_total[dim] * 100, 2)
              for dim in dim_total}
    scores["avg"] = round(avg_acc, 2)
    scores["total"] = total
    scores_path = os.path.join(result_dir, "scores.json")
    with open(scores_path, "w") as f:
        json.dump(scores, f, indent=2)
    print(f"Scores saved to {scores_path}")
    return scores


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--result_dir", required=True, help="Directory containing result JSONL files")
    args = p.parse_args()
    score_results(args.result_dir)


if __name__ == "__main__":
    main()
