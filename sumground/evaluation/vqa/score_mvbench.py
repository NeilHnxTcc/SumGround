"""
Score MVBench multi-choice results.

Usage:
    python -m sumground.evaluation.vqa.score_mvbench --result_dir sumground/evaluation/vqa/results/mvbench/<run_name>
"""

import argparse
import json
import os
from collections import defaultdict


def score_results(result_dir):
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

    task_correct = defaultdict(int)
    task_total = defaultdict(int)
    total_correct = 0

    for r in records:
        pred   = r.get("pred")
        target = r.get("target")
        task   = r.get("task", "unknown")
        correct = int(pred == target) if pred is not None else 0
        task_correct[task] += correct
        task_total[task]   += 1
        total_correct += correct

    total = len(records)
    avg_acc = total_correct / total * 100 if total > 0 else 0.0

    print(f"\n{'='*60}")
    print(f"MVBench Results — {result_dir}")
    print(f"{'='*60}")
    print(f"{'Task':<35} {'Correct':>8} {'Total':>8} {'Acc':>8}")
    print(f"{'-'*60}")
    for task in sorted(task_total.keys()):
        acc = task_correct[task] / task_total[task] * 100
        print(f"{task:<35} {task_correct[task]:>8} {task_total[task]:>8} {acc:>7.1f}%")
    print(f"{'-'*60}")
    print(f"{'Average':<35} {total_correct:>8} {total:>8} {avg_acc:>7.1f}%")
    print(f"{'='*60}\n")

    scores = {t: round(task_correct[t] / task_total[t] * 100, 2) for t in task_total}
    scores["avg"]   = round(avg_acc, 2)
    scores["total"] = total
    scores_path = os.path.join(result_dir, "scores.json")
    with open(scores_path, "w") as f:
        json.dump(scores, f, indent=2)
    print(f"Scores saved to {scores_path}")
    return scores


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--result_dir", required=True)
    args = p.parse_args()
    score_results(args.result_dir)


if __name__ == "__main__":
    main()
